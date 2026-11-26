"""Signature loss: squared distance between standardised expected signatures."""

import copy
import typing

import torch
from torch import nn

from .scaling import LogDtScaler, PathScaler, valid_mask
from .signature import signature, signature_length

# A signature coordinate with a smaller reference std gets sigma = 1 and stays at its natural scale. Matches the
# paper's final runs (signature_std_threshold = 1e-7); the dtype floor of the scalers (1.2e-6) drops more levels.
SIG_STD_FLOOR = 1e-7


def to_signature_path(
    times: torch.Tensor, lengths: torch.Tensor, time_scaler: LogDtScaler
) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """Two-channel path of each sequence: channel 0 the scaled interarrival time, channel 1 the event time.

    Shape change: ``(N, L+1, 1) -> (N, L, 2)``, and ``counts (N,)``, the number of events. Interarrival times are masked
    by ``lengths`` **before** the log: differencing the padding gives ``dt = 0``, and ``log(1e-8)`` would add a large
    spurious jump. Each row is padded by repeating its last valid point, detached as in the paper code: with the exact
    padding gradient, training on hawkes_3x3 collapses. A row with no events is padded with zeros.
    """
    counts = (lengths - 1).clamp(min=0)
    mask = valid_mask(counts, times.shape[1] - 1).unsqueeze(-1)  # (N, L, 1)
    dts = times.diff(dim=1)
    scaled = time_scaler(torch.where(mask, dts, torch.ones_like(dts)))
    points = torch.cat([scaled, times[:, 1:]], dim=2)  # (N, L, 2)
    rows = torch.arange(points.shape[0], device=points.device)
    last = points[rows, (counts - 1).clamp(min=0)].unsqueeze(1).detach()  # the repeated copies carry no gradient
    last = torch.where((counts > 0).view(-1, 1, 1), last, torch.zeros_like(last))
    return torch.where(mask, points, last), counts


class SignatureLoss(nn.Module):
    """``sum_j ((mean_batch S(generated)_j - mu_j) / sigma_j)^2`` over signature coordinates, no square root.

    ``mu`` and ``sigma`` are the mean and standard deviation of the reference signatures. Call ``fit`` on training
    data before scoring; reference data needs at least two sequences and nonzero path variation. ``fit_target``
    refits only the target, which is how validation and test scores are made.
    """

    def __init__(self, degree: int = 4) -> None:
        super().__init__()
        self.degree = degree
        size = signature_length(2, degree)
        self.time_scaler = LogDtScaler()
        self.path_scaler = PathScaler()
        self.register_buffer("sig_mean", torch.zeros(size))
        self.register_buffer("sig_std", torch.ones(size))

    @torch.no_grad()
    def fit(
        self, times: torch.Tensor, lengths: torch.Tensor, time_scaler: typing.Optional[LogDtScaler] = None
    ) -> "SignatureLoss":
        """Fit the interarrival-time scale (or copy the given one), the path scaler and the target on reference data."""
        device = self.sig_mean.device
        times, lengths = times.to(device), lengths.to(device)
        if time_scaler is None:
            self.time_scaler.fit(times, lengths)
        else:
            self.time_scaler = copy.deepcopy(time_scaler).to(device)
        paths, counts = to_signature_path(times, lengths, self.time_scaler)
        self.path_scaler.fit(paths, counts)
        return self.fit_target(times, lengths)

    @torch.no_grad()
    def fit_target(self, times: torch.Tensor, lengths: torch.Tensor) -> "SignatureLoss":
        """Refit only ``mu`` and ``sigma``, keeping both scalers."""
        device = self.sig_mean.device
        sigs = self._signatures(times.to(device), lengths.to(device))
        if sigs.shape[0] < 2:
            raise ValueError("Need at least two reference sequences to fit the target.")
        self.sig_mean.copy_(sigs.mean(dim=0))
        std = sigs.std(dim=0)
        self.sig_std.copy_(torch.where(std < SIG_STD_FLOOR, torch.ones_like(std), std))
        return self

    def forward(self, times: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Loss of a batch of sequences in the data contract."""
        standardised = (self._signatures(times, lengths) - self.sig_mean) / self.sig_std
        return standardised.mean(dim=0).pow(2).sum()

    def _signatures(self, times: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        paths, _ = to_signature_path(times, lengths, self.time_scaler)
        return signature(self.path_scaler(paths), self.degree)
