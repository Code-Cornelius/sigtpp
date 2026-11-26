"""SIGTPP with an additional teacher-forced next-event regression objective."""

import math
import typing

import torch
import torch.nn.functional as F

from src.data_types.exceptions import SkipConfig
from src.nn.architectures.architecture_one_to_one import ArchitectureOneToOne
from src.nn.architectures.mark_prediction_utils import extract_marks_without_anchor_from_batch
from src.utils import tpp_utils


class ArchitectureSigReg(ArchitectureOneToOne):
    """Extend SIGTPP with masked teacher-forced MAE or MSE supervision.

    The inherited signature branch is untouched: the shared generator is always
    built stochastic, and ``noise_mode`` is applied per call on the teacher-forced
    path only. So ``noise_mode='fixed'`` de-noises the one-step regression
    prediction while the unconditional rollout feeding the signature loss and all
    of validation keeps sampling normally.

    For the controlled experiment, configure ``use_teacher_forcing=False`` so the
    signature branch remains fully unconditional, while this subclass always uses
    real history for its separate one-step regression term.

    ``noise_mode`` semantics:
    - ``existing``: the target is compared with a sampled draw, using fresh
      decoder noise.
    - ``fixed``: the decoder's ``log(Exp(1))`` seed is replaced by its mean
      ``-gamma`` for this call. This is a deterministic mean-noise plug-in for
      both MAE and MSE, not an exact conditional median or mean after the
      nonlinear decoder.
    """

    REGRESSION_LOSS_TYPES: typing.Final = frozenset({"mae", "mse"})
    NOISE_MODES: typing.Final = frozenset({"existing", "fixed"})

    def __init__(
        self,
        *args,
        regression_loss_type: str = "mae",
        lambda_regression: float = 1.0,
        noise_mode: str = "existing",
        **kwargs,
    ):
        regression_loss_type = str(regression_loss_type).strip().lower()
        if regression_loss_type not in self.REGRESSION_LOSS_TYPES:
            raise ValueError(
                "regression_loss_type must be one of "
                f"{sorted(self.REGRESSION_LOSS_TYPES)}, got {regression_loss_type!r}."
            )

        lambda_regression = float(lambda_regression)
        if not math.isfinite(lambda_regression) or lambda_regression < 0.0:
            raise ValueError(f"lambda_regression must be finite and non-negative, got {lambda_regression!r}.")

        noise_mode = str(noise_mode).strip().lower()
        if noise_mode not in self.NOISE_MODES:
            raise ValueError(f"noise_mode must be one of {sorted(self.NOISE_MODES)}, got {noise_mode!r}.")

        # At zero weight the loss type and noise mode change nothing, so keep one
        # canonical control cell and skip its duplicates.
        if lambda_regression == 0.0 and (regression_loss_type != "mae" or noise_mode != "existing"):
            raise SkipConfig(
                "lambda_regression=0 has one canonical control: "
                "regression_loss_type='mae' and noise_mode='existing'."
            )

        self.regression_loss_type = regression_loss_type
        self.lambda_regression = lambda_regression
        self.noise_mode = noise_mode

        # No deterministic_model here on purpose: that switch is fixed at construction
        # and is shared by both branches, so it would also de-noise the signature
        # rollout. noise_mode is applied per call in the regression pass instead.
        super().__init__(*args, **kwargs)

    @property
    def _regression_deterministic(self) -> bool:
        """Whether the teacher-forced regression pass suppresses decoder noise."""
        return self.noise_mode == "fixed"

    @property
    def regression_enabled(self) -> bool:
        """Whether the extra teacher-forced pass and its loss are active."""
        return self.lambda_regression > 0.0

    def _teacher_forced_regression_tensors(
        self,
        batch: typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return aligned predictions, targets, and valid-position mask.

        Shape change: anchored cumulative times ``(N, L+1, 1)`` become
        next-event tensors ``(N, L-1, 1)``. Position ``k`` compares predicted
        tau_{k+2} with the real tau_{k+2}; copied tau_1 and padded positions are
        excluded.
        """
        data_dts_lens, data_dts_scaled = tpp_utils.cum_times_to_log_inter_times(batch, self.scaler_exp)
        marks = extract_marks_without_anchor_from_batch(batch) if self.use_marks else None
        teacher_forced_samples, _, _ = self.sample(
            starting_times=batch[0][:, :1],
            log_inter_arr_times=data_dts_scaled,
            marks=marks,
            deterministic=self._regression_deterministic,
        )

        prediction = teacher_forced_samples[:, 1:, :]
        target = data_dts_scaled[:, 1:, :]
        if prediction.shape != target.shape:
            raise RuntimeError(
                "Teacher-forced prediction/target shapes differ: "
                f"{tuple(prediction.shape)} != {tuple(target.shape)}."
            )

        valid_counts = (data_dts_lens - 1).clamp_min(0)
        positions = torch.arange(prediction.shape[1], device=prediction.device)
        valid_mask = positions.unsqueeze(0) < valid_counts.to(prediction.device).unsqueeze(1)
        valid_mask = valid_mask.unsqueeze(-1).expand_as(prediction)
        return prediction, target, valid_mask

    def _compute_teacher_forced_regression_loss(
        self,
        batch: typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        prediction, target, valid_mask = self._teacher_forced_regression_tensors(batch)

        valid_prediction = prediction.masked_select(valid_mask)
        valid_target = target.masked_select(valid_mask)
        if not torch.isfinite(valid_prediction).all():
            raise FloatingPointError("Teacher-forced regression prediction contains non-finite valid values.")
        if not torch.isfinite(valid_target).all():
            raise FloatingPointError("Teacher-forced regression target contains non-finite valid values.")

        # Make invalid entries finite before applying the elementwise loss. This
        # supports both the live constant-padding convention and any future
        # NaN-padded batches (NaN * 0 would otherwise remain NaN).
        safe_prediction = torch.where(valid_mask, prediction, torch.zeros_like(prediction))
        safe_target = torch.where(valid_mask, target, torch.zeros_like(target))
        loss_fn = F.l1_loss if self.regression_loss_type == "mae" else F.mse_loss
        pointwise = loss_fn(safe_prediction, safe_target, reduction="none")
        valid_weight = valid_mask.to(pointwise.dtype)
        regression_loss = (pointwise * valid_weight).sum() / valid_weight.sum().clamp_min(1.0)

        if not torch.isfinite(regression_loss):
            raise FloatingPointError("Teacher-forced regression loss is non-finite.")
        if torch.is_grad_enabled() and not regression_loss.requires_grad:
            raise RuntimeError("Teacher-forced regression loss is detached from the prediction head.")
        return regression_loss

    def _augment_training_loss(
        self,
        batch: typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        total_loss: torch.Tensor,
    ) -> typing.Tuple[torch.Tensor, typing.Dict[str, torch.Tensor]]:
        if not self.regression_enabled:
            # In particular, lambda_regression=0 performs no additional forward
            # pass and consumes no random numbers.
            return total_loss, {}

        regression_loss = self._compute_teacher_forced_regression_loss(batch)
        total_loss = total_loss + self.lambda_regression * regression_loss
        return total_loss, {"regression": regression_loss}
