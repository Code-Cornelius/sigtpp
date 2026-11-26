"""Train-fitted preprocessing for signature paths."""

import logging
import typing

import torch
from torch import nn

logger = logging.getLogger(__name__)

from src.data_transformations.standardscaler import StandardScaler
from src.data_transformations.statscompute import variable_len_standard_stats
from src.metrics.anchors.terminal_anchor_mode import TerminalAnchorMode
from src.metrics.anchors.terminal_anchor_strategy import (
    TerminalAnchorStrategy,
    make_anchor_strategy,
)
from src.metrics.totalvar import total_var
from src.utils import tpp_utils


class SigPathPreprocessor(nn.Module):
    """Fit and apply the native signature-path transform."""

    def __init__(
        self,
        time_max: float,
        scaler_exp: typing.Optional[typing.Callable] = None,
        terminal_anchor_mode: typing.Optional[TerminalAnchorMode] = None,
        anchor_strategy: typing.Optional[TerminalAnchorStrategy] = None,
    ) -> None:
        """Build the transform from either an anchor mode or a ready-made strategy.

        Args:
            time_max: Horizon used when appending the terminal anchor.
            scaler_exp: Scaler needed to build a RESIDUAL strategy. Unused when
                ``anchor_strategy`` is given.
            terminal_anchor_mode: Mode to build the strategy from. Defaults to
                FREE_ENDPOINT. Mutually exclusive with ``anchor_strategy``.
            anchor_strategy: Existing strategy, passed when the owner already holds
                one so both apply the same anchor.
        """
        super().__init__()
        if anchor_strategy is not None:
            if terminal_anchor_mode is not None:
                raise ValueError("Pass either terminal_anchor_mode or anchor_strategy, not both.")
            self.anchor_strategy = anchor_strategy
        else:
            mode = TerminalAnchorMode.FREE_ENDPOINT if terminal_anchor_mode is None else terminal_anchor_mode
            self.anchor_strategy = make_anchor_strategy(mode, scaler_exp=scaler_exp)
        self.time_max = float(time_max)
        self.scaler_std: typing.Optional[StandardScaler] = None
        self.total_vars: typing.Optional[float] = None

    @property
    def is_fitted(self) -> bool:
        return self.scaler_std is not None and self.total_vars is not None

    def fit(
        self,
        target_seqs: torch.Tensor,
        seq_lens: typing.Optional[torch.Tensor] = None,
    ) -> "SigPathPreprocessor":
        """Fit standardisation and total-variation statistics on train paths."""
        target_with_zero = tpp_utils.insert_zero_beg(target_seqs)
        target_anchored = self.anchor_strategy.append(
            target_with_zero, self.time_max, seq_lens=seq_lens
        )
        if seq_lens is not None:
            effective_lens = seq_lens + 1 + self.anchor_strategy.terminal_anchor_extra_len()
            means, stds = variable_len_standard_stats(target_anchored, effective_lens, True)
        else:
            means = target_anchored.mean((0, 1))
            stds = target_anchored.std((0, 1))

        # Channel 1 holds the cumulative times: keep its mean so the paths still start at
        # zero and stay increasing once the zero anchor is inserted at the front.
        means[1] = 0.0
        self.scaler_std = StandardScaler(means=means, stds=stds)
        scaled_targets = self.scaler_std(target_anchored)
        with torch.no_grad():
            self.total_vars = total_var(scaled_targets).mean().item()
        logger.debug("Total vars of the paths %s", self.total_vars)
        return self

    def transform(
        self,
        paths: torch.Tensor,
        seq_lens: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply fitted preprocessing to constant-padded paths."""
        if not self.is_fitted:
            raise RuntimeError("SigPathPreprocessor must be fitted before transform")
        assert self.scaler_std is not None
        assert self.total_vars is not None
        transformed = tpp_utils.insert_zero_beg(paths)
        transformed = self.anchor_strategy.append(transformed, self.time_max, seq_lens=seq_lens)
        transformed = self.scaler_std(transformed)
        return transformed / self.total_vars

    def fit_transform(
        self,
        paths: torch.Tensor,
        seq_lens: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.fit(paths, seq_lens).transform(paths, seq_lens)

    def forward(
        self,
        paths: torch.Tensor,
        seq_lens: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Satisfy TPPMetrics' positional two-argument callable contract."""
        return self.transform(paths, seq_lens)
