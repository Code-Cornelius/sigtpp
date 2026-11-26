"""Masks and train-fitted scalers.

Data contract (float32, one device), without marks:

- times ``(N, L+1, 1)``: cumulative event times, zero anchor at index 0, padding repeats the last valid time;
- lengths ``(N,)`` long: valid entries including the anchor, so a sequence has ``lengths - 1`` events, possibly 0.
"""

import typing

import torch
from torch import nn

LOG_SHIFT = 1e-8  # log(dt + LOG_SHIFT)
STD_FLOOR = max(10.0 * torch.finfo(torch.float32).eps, 1e-12)  # a near-constant channel gets std 1


def valid_mask(lengths: torch.Tensor, width: int) -> torch.Tensor:
    """``(N, width)`` bool, True where ``index < lengths``."""
    return torch.arange(width, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


def masked_mean_std(values: torch.Tensor, mask: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and population std over the masked entries of ``(N, L, D)`` values."""
    weights = mask.unsqueeze(-1).to(values.dtype)
    count = weights.sum(dim=(0, 1)).clamp(min=1.0)
    safe = torch.where(mask.unsqueeze(-1), values, torch.zeros_like(values))
    mean = safe.sum(dim=(0, 1)) / count
    std = (((safe - mean).pow(2) * weights).sum(dim=(0, 1)) / count).sqrt()
    return mean, torch.where(std < STD_FLOOR, torch.ones_like(std), std)


class LogDtScaler(nn.Module):
    """``s(dt) = (log(dt + 1e-8) - mean) / std``, fitted on all valid training interarrival times."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))

    @torch.no_grad()
    def fit(self, times: torch.Tensor, lengths: torch.Tensor) -> "LogDtScaler":
        dts = times.diff(dim=1)  # (N, L, 1)
        mean, std = masked_mean_std(torch.log(dts + LOG_SHIFT), valid_mask(lengths - 1, dts.shape[1]))
        self.mean.copy_(mean.squeeze())
        self.std.copy_(std.squeeze())
        return self

    def forward(self, dts: torch.Tensor) -> torch.Tensor:
        return (torch.log(dts + LOG_SHIFT) - self.mean) / self.std

    def inverse(self, scaled: torch.Tensor) -> torch.Tensor:
        # Zero gaps are valid events; extending the decoder's lower bound must not make a gap negative.
        return (torch.exp(scaled * self.std + self.mean) - LOG_SHIFT).clamp(min=0.0)


class PathScaler(nn.Module):
    """Insert the origin, standardise each channel, divide by the mean L1 total variation of the training paths.

    Channel 1 (event time) keeps mean 0, so paths start at zero and increase in time.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(2))
        self.register_buffer("std", torch.ones(2))
        self.register_buffer("total_variation", torch.ones(()))

    @staticmethod
    def _with_origin(paths: torch.Tensor) -> torch.Tensor:
        """``(N, M, 2) -> (N, M+1, 2)`` with a zero point first."""
        return torch.cat([paths.new_zeros(paths.shape[0], 1, paths.shape[2]), paths], dim=1)

    @torch.no_grad()
    def fit(self, paths: torch.Tensor, counts: torch.Tensor) -> "PathScaler":
        """``paths`` ``(N, M, 2)`` padded, ``counts`` ``(N,)`` valid points per path."""
        with_origin = self._with_origin(paths)
        mean, std = masked_mean_std(with_origin, valid_mask(counts + 1, with_origin.shape[1]))
        mean[1] = 0.0
        self.mean.copy_(mean)
        self.std.copy_(std)
        scaled = (with_origin - self.mean) / self.std
        self.total_variation.copy_(scaled.diff(dim=1).abs().sum(dim=(1, 2)).mean())
        return self

    def forward(self, paths: torch.Tensor) -> torch.Tensor:
        """``(N, M, 2) -> (N, M+1, 2)``."""
        return (self._with_origin(paths) - self.mean) / self.std / self.total_variation
