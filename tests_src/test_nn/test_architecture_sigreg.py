"""Focused tests for the SIGTPP + next-event regression architecture."""

import types
from unittest.mock import patch

import pytest

pytest.importorskip("signatory")

import torch
import torch.nn as nn

from src.data_types.exceptions import SkipConfig
from src.data_types.sigw_loss_data_props import SigWLossDataProps
from src.nn.architectures.architecture_one_to_one import ArchitectureOneToOne
from src.nn.architectures.architecture_sigreg import ArchitectureSigReg
from src.nn.architectures.architecture_types import Architectures
from test.paper_experiments.training_helpers import load_experiment_config
from test.paper_experiments.trainingmanager import TrainingManager


class _IdentityScaler:
    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        return values


def _make_lightweight_model(loss_type: str = "mae") -> ArchitectureSigReg:
    """Build only the state needed by the isolated regression-loss helpers."""
    model = ArchitectureSigReg.__new__(ArchitectureSigReg)
    nn.Module.__init__(model)
    model.regression_loss_type = loss_type
    model.lambda_regression = 1.0
    model.noise_mode = "existing"
    model.use_marks = False
    model.scaler_exp = _IdentityScaler()
    model.prediction_parameter = nn.Parameter(
        torch.tensor(
            [
                [[2.0], [2.0], [6.0]],
                [[4.0], [100.0], [100.0]],
            ]
        )
    )

    def _sample(
        self,
        *,
        num_seq=None,
        starting_times=None,
        log_inter_arr_times=None,
        marks=None,
        deterministic=None,
    ):
        assert num_seq is None
        assert starting_times is not None
        assert log_inter_arr_times is not None
        assert marks is None
        # The regression pass must always state its noise intent explicitly rather
        # than inheriting the shared decoder's construction-time default.
        assert deterministic is not None
        samples = torch.cat(
            [log_inter_arr_times[:, :1, :], self.prediction_parameter],
            dim=1,
        )
        return samples, torch.empty(0), None

    model.sample = types.MethodType(_sample, model)
    return model


def _variable_length_batch():
    # Shape (N=2, L+1=5, D=1). Sequence 2 has only two real events;
    # its final two cumulative entries are constant padding.
    cumulative_times = torch.tensor(
        [
            [[0.0], [1.0], [3.0], [6.0], [10.0]],
            [[0.0], [2.0], [5.0], [5.0], [5.0]],
        ]
    )
    lengths = torch.tensor([5, 3])
    marks = torch.zeros((2, 5), dtype=torch.long)
    return cumulative_times, lengths, marks


def _make_cumulative_times(n: int, events: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    inter_arrivals = torch.rand(n, events, 1, generator=generator) + 0.1
    return torch.cat(
        [torch.zeros(n, 1, 1), inter_arrivals.cumsum(dim=1)],
        dim=1,
    )


def _build_full_model(noise_mode: str = "existing") -> ArchitectureSigReg:
    torch.manual_seed(0)
    n, events = 24, 6
    train = _make_cumulative_times(n, events, seed=1)
    val = _make_cumulative_times(n, events, seed=2)
    lengths = torch.full((n,), events + 1, dtype=torch.long)
    marks = torch.zeros((n, events + 1), dtype=torch.long)
    return ArchitectureSigReg(
        data_train=train,
        data_train_lens=lengths,
        data_val=val,
        data_val_lens=lengths.clone(),
        train_marks=marks,
        val_marks=marks.clone(),
        period_plot_val=9999,
        loss_properties=SigWLossDataProps(3, False, True),
        learning_rate=1.0e-4,
        concentration_factor=1.0,
        hid_size_rep=8,
        use_teacher_forcing=False,
        t_max=10,
        num_marks=1,
        total_epochs=10,
        enable_plot=False,
        regression_loss_type="mae",
        lambda_regression=0.25,
        noise_mode=noise_mode,
    )


def test_sigreg_is_a_distinct_registered_sigtpp_subclass():
    assert Architectures("SIGREG") is Architectures.SIGREG
    assert Architectures.get_model_class(Architectures.SIGREG) is ArchitectureSigReg
    assert issubclass(ArchitectureSigReg, ArchitectureOneToOne)
    assert Architectures.is_sigtpp_family(Architectures.SIGREG)
    assert "train_regression" in Architectures.get_metrics(Architectures.SIGREG, num_marks=1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"regression_loss_type": "rmse"}, "regression_loss_type"),
        ({"lambda_regression": -1.0}, "lambda_regression"),
        ({"lambda_regression": float("inf")}, "lambda_regression"),
        ({"regression_loss_type": "none"}, "regression_loss_type"),
        ({"noise_mode": "disabled"}, "noise_mode"),
    ],
)
def test_invalid_regression_configuration_fails_before_parent_initialisation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ArchitectureSigReg(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"regression_loss_type": "mse", "lambda_regression": 0.0},
        {"lambda_regression": 0.0, "noise_mode": "fixed"},
    ],
)
def test_duplicate_lambda_zero_controls_are_skipped(kwargs):
    with pytest.raises(SkipConfig, match="one canonical control"):
        ArchitectureSigReg(**kwargs)


def test_canonical_lambda_zero_control_builds():
    with patch.object(ArchitectureOneToOne, "__init__", return_value=None) as parent_init:
        model = ArchitectureSigReg(
            regression_loss_type="mae",
            lambda_regression=0.0,
            noise_mode="existing",
        )

    parent_init.assert_called_once_with()
    assert model.regression_enabled is False


@pytest.mark.parametrize(
    ("noise_mode", "expected_deterministic"),
    [("existing", False), ("fixed", True)],
)
def test_noise_mode_selects_the_per_call_regression_noise_only(noise_mode, expected_deterministic):
    """noise_mode must never reach the parent as a construction-time switch.

    ``deterministic_model`` is fixed at construction and shared by both branches,
    so passing it there would also de-noise the signature rollout.
    """
    with patch.object(ArchitectureOneToOne, "__init__", return_value=None) as parent_init:
        model = ArchitectureSigReg(noise_mode=noise_mode)

    assert "deterministic_model" not in parent_init.call_args.kwargs
    assert model._regression_deterministic is expected_deterministic


def test_teacher_forced_alignment_and_mask_exclude_seed_and_padding():
    model = _make_lightweight_model()
    prediction, target, valid_mask = model._teacher_forced_regression_tensors(_variable_length_batch())

    assert prediction.shape == target.shape == valid_mask.shape == (2, 3, 1)
    torch.testing.assert_close(
        target.contiguous(),
        torch.tensor(
            [
                [[2.0], [3.0], [4.0]],
                [[3.0], [0.0], [0.0]],
            ]
        ),
    )
    assert valid_mask.squeeze(-1).tolist() == [
        [True, True, True],
        [True, False, False],
    ]
    # tau_1 is copied by the generator and intentionally absent from both
    # tensors; no signature terminal anchor is constructed on this path.


@pytest.mark.parametrize(
    ("loss_type", "expected_loss"),
    [("mae", 1.0), ("mse", 1.5)],
)
def test_mae_and_mse_share_masking_and_backpropagate(loss_type, expected_loss):
    model = _make_lightweight_model(loss_type)
    loss = model._compute_teacher_forced_regression_loss(_variable_length_batch())

    torch.testing.assert_close(loss, torch.tensor(expected_loss))
    assert torch.isfinite(loss)
    loss.backward()

    assert model.prediction_parameter.grad is not None
    assert model.prediction_parameter.grad.abs().sum() > 0
    # The padded predictions were deliberately extreme but receive no gradient.
    torch.testing.assert_close(
        model.prediction_parameter.grad[1, 1:],
        torch.zeros_like(model.prediction_parameter.grad[1, 1:]),
    )


def test_sequences_without_a_next_event_contribute_zero_safely():
    model = _make_lightweight_model()
    cumulative_times = torch.tensor(
        [
            [[0.0], [1.0], [1.0], [1.0], [1.0]],
            [[0.0], [2.0], [2.0], [2.0], [2.0]],
        ]
    )
    batch = (
        cumulative_times,
        torch.tensor([2, 2]),
        torch.zeros((2, 5), dtype=torch.long),
    )

    loss = model._compute_teacher_forced_regression_loss(batch)

    assert torch.isclose(loss, torch.tensor(0.0))
    assert loss.requires_grad
    loss.backward()
    torch.testing.assert_close(
        model.prediction_parameter.grad,
        torch.zeros_like(model.prediction_parameter.grad),
    )


def test_lambda_zero_preserves_loss_and_skips_the_extra_forward_pass():
    model = _make_lightweight_model()
    model.lambda_regression = 0.0

    def _unexpected_sample(*args, **kwargs):
        raise AssertionError("lambda_regression=0 must not perform the supervised pass")

    model.sample = _unexpected_sample
    signature_loss = torch.tensor(2.5, requires_grad=True)
    batch = _variable_length_batch()
    torch.manual_seed(0)
    rng_state_before = torch.get_rng_state()
    total_loss, metrics = model._augment_training_loss(batch, signature_loss)

    assert total_loss is signature_loss
    assert metrics == {}
    assert torch.equal(torch.get_rng_state(), rng_state_before)


def test_regression_weight_is_added_without_detaching_the_loss():
    model = _make_lightweight_model()
    model.lambda_regression = 0.25
    signature_loss = torch.tensor(2.0, requires_grad=True)

    total_loss, metrics = model._augment_training_loss(_variable_length_batch(), signature_loss)

    torch.testing.assert_close(total_loss, torch.tensor(2.25))
    torch.testing.assert_close(metrics["regression"], torch.tensor(1.0))
    assert total_loss.requires_grad


def test_regression_term_alone_backpropagates_to_decoder_head():
    model = _build_full_model()
    model.train()
    batch = (
        _make_cumulative_times(8, 6, seed=3),
        torch.full((8,), 7, dtype=torch.long),
        torch.zeros((8, 7), dtype=torch.long),
    )

    regression_loss = model._compute_teacher_forced_regression_loss(batch)
    regression_loss.backward()

    decoder_grads = [
        parameter.grad for parameter in model.generator.decoder.network.parameters() if parameter.requires_grad
    ]
    assert decoder_grads
    assert all(grad is None or torch.isfinite(grad).all().item() for grad in decoder_grads)
    assert any(grad is not None and grad.abs().sum().item() > 0 for grad in decoder_grads)


def test_combined_training_step_runs_signature_and_teacher_forced_paths():
    model = _build_full_model()
    model.train()
    batch_data = _make_cumulative_times(8, 6, seed=3)
    batch = (
        batch_data,
        torch.full((8,), 7, dtype=torch.long),
        torch.zeros((8, 7), dtype=torch.long),
    )

    signature_calls = {"count": 0}
    original_compute_loss = model.sigw1metric_train.compute_loss

    def _tracked_compute_loss(self, paths):
        signature_calls["count"] += 1
        return original_compute_loss(paths)

    model.sigw1metric_train.compute_loss = types.MethodType(
        _tracked_compute_loss,
        model.sigw1metric_train,
    )
    loss = model.training_step(batch, 0)

    assert signature_calls["count"] == 1
    assert torch.isfinite(loss).item()
    assert loss.grad_fn is not None
    loss.backward()
    decoder_grads = [
        parameter.grad for parameter in model.generator.decoder.network.parameters() if parameter.requires_grad
    ]
    assert any(grad is not None and grad.abs().sum().item() > 0 for grad in decoder_grads)


def test_prediction_k_depends_only_on_real_history_up_to_position_k():
    """Pin WHAT each teacher-forced prediction is conditioned on.

    ``prediction[k]`` predicts tau_{k+2} from the real history tau_1..tau_{k+1},
    i.e. ``data_dts_scaled`` positions ``0..k``. Perturbing the inter-arrival at
    position ``j`` must therefore leave every prediction before ``j`` bit-identical
    and change every prediction from ``j`` onwards.

    The mock-based alignment tests above cannot see this: they stub ``sample``, so
    they verify the slicing convention but never the generator's actual
    conditioning. Without this test, a shape-preserving shift of the latent history
    inside ``generate_with_history`` passes the whole suite unnoticed.
    """
    # noise_mode="fixed" removes decoder noise on this path, so any difference is
    # attributable to conditioning rather than sampling.
    model = _build_full_model(noise_mode="fixed")
    model.eval()

    events, perturb_at = 6, 2
    base_cum = _make_cumulative_times(8, events, seed=11)
    lengths = torch.full((8,), events + 1, dtype=torch.long)
    marks = torch.zeros((8, events + 1), dtype=torch.long)

    # Shifting every cumulative time from index perturb_at+1 onwards changes exactly
    # one inter-arrival: tau_{perturb_at+1}, i.e. scaled position `perturb_at`.
    shifted_cum = base_cum.clone()
    shifted_cum[:, perturb_at + 1 :, :] += 0.5

    with torch.no_grad():
        base_pred, _, _ = model._teacher_forced_regression_tensors((base_cum, lengths, marks))
        shifted_pred, _, _ = model._teacher_forced_regression_tensors((shifted_cum, lengths, marks))

    # Untouched history -> identical predictions strictly before the perturbation.
    torch.testing.assert_close(
        base_pred[:, :perturb_at],
        shifted_pred[:, :perturb_at],
        rtol=0.0,
        atol=0.0,
    )
    # From the perturbation onwards the history differs, so predictions must move.
    changed = (base_pred[:, perturb_at:] - shifted_pred[:, perturb_at:]).abs()
    assert changed.max().item() > 1e-6


def test_fixed_noise_mode_does_not_de_noise_the_shared_generator():
    """noise_mode='fixed' must be scoped to the regression pass only."""
    model = _build_full_model(noise_mode="fixed")
    model.eval()

    events = 6
    batch = (
        _make_cumulative_times(8, events, seed=12),
        torch.full((8,), events + 1, dtype=torch.long),
        torch.zeros((8, events + 1), dtype=torch.long),
    )

    with torch.no_grad():
        first, _, _ = model._teacher_forced_regression_tensors(batch)
        second, _, _ = model._teacher_forced_regression_tensors(batch)
    # Regression pass is de-noised: repeated calls agree exactly.
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)

    # The shared decoder is still stochastic, so the unconditional signature
    # rollout and validation keep sampling normally.
    assert model.generator.decoder.deterministic_model is False
    history = torch.randn(4, 5, model.hid_size_rep)
    cum_time = torch.randn(4, 5, 1)
    with torch.no_grad():
        draw_a = model.generator.decoder(history, history, cum_time)
        draw_b = model.generator.decoder(history, history, cum_time)
    assert not torch.equal(draw_a, draw_b)


def test_primary_config_keeps_signature_generation_unconditional():
    config = load_experiment_config("hawkes/sigreg.yaml")
    parameters = config["parameter_sets"]

    assert config["version"] == "sigreg"
    assert config["server_training"] is True
    assert config["n_bootstraps"] == 1
    assert config["refine_best_n_bootstraps"] == 100
    assert config["keep_top_k_models"] == -1
    assert config["ablation_axis"] == "lambda_regression"
    assert config["evaluate_winner_on_test"] is False
    assert parameters["use_teacher_forcing"] == [False]
    assert parameters["regression_loss_type"] == ["mae", "mse"]
    assert parameters["lambda_regression"] == [0.0, 0.1, 1.0]
    assert parameters["noise_mode"] == ["existing", "fixed"]
    assert parameters["hid_size_rep"] == [32]
    assert parameters["terminal_anchor"] == ["free_endpoint"]
    assert parameters["detach_cum_channel"] == [False]
    assert parameters["concentration_factor"] == [1.0]
    assert parameters["mark_loss_weight"] == [0.1]


def test_training_manager_knows_sigreg_plot_periods():
    assert Architectures.SIGREG in TrainingManager._PERIOD_PLOT_VAL_LOCAL
    assert Architectures.SIGREG in TrainingManager._PERIOD_PLOT_VAL_SERVER
