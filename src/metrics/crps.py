import logging

import torch

logger = logging.getLogger(__name__)


from src.metrics.gpu_safe_wrapper import gpu_memory_safe
from src.metrics.reduce_weighted import reduce_weighted_per_num_samples

from src.data_transformations.statscompute import nanmean


def get_crps_loss_fine_grain_SORTED(samples: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    CRPS for samples [N, L, S] and targets [N, L], using the sorted-samples trick.
    NaNs in `samples` are ignored along the S dimension (variable # of valid draws).
    If all S are NaN for a timestep, the result is NaN for that [N, L] entry.
    """
    targets = targets.unsqueeze(-1)  # [N, L, 1]

    # Term 1: E[|X - y|] over valid samples (NaN-aware mean along S)
    term1 = nanmean(torch.abs(samples - targets), dim=-1)  # [N, L]

    # ---- Term 2: 0.5 * E|X - X'| via identity ----
    # Identity: sum_{i,j} |x_i - x_j| = 2 * sum_{k=1..m} (2k - m - 1) * x_(k)
    # => term2 = (1 / m^2) * sum_{k=1..m} (2k - m - 1) * x_(k)
    # where m = number of valid (non-NaN) samples for that [N, L].

    valid = ~torch.isnan(samples)  # [N, L, S]
    m = valid.sum(dim=-1)  # [N, L], integer counts of valid samples

    # Push NaNs to the end for sorting by replacing with +inf, then sort ascending
    x_filled = torch.where(valid, samples, float('inf'))
    x_sorted, _ = torch.sort(x_filled, dim=-1)  # [N, L, S], +inf at the end

    S = samples.shape[-1]
    k = torch.arange(1, S + 1, device=samples.device, dtype=samples.dtype).view(1, 1, S)  # 1..S
    m_f = m.to(samples.dtype).unsqueeze(-1)  # [N, L, 1]

    # Only the first m positions are valid after sorting (the rest are +inf placeholders).
    mask = k <= m_f  # [N, L, S], True for k = 1..m

    # Zero-out the invalid tail to avoid 0 * inf issues and to exclude from sums
    x_sorted = torch.where(mask, x_sorted, torch.zeros((), device=samples.device, dtype=samples.dtype))

    # Weights: (2k - m - 1) with m specific to each [N, L]
    w = torch.where(mask, 2 * k - m_f - 1, torch.zeros((), device=samples.device, dtype=samples.dtype))

    numerator = (w * x_sorted).sum(dim=-1)  # [N, L]
    denom = (m_f.squeeze(-1) ** 2).clamp_min(1)  # avoid div-by-zero for m=0
    term2 = numerator / denom
    term2 = term2.masked_fill(m == 0, float('nan'))  # if no valid samples, define as NaN

    return term1 - term2  # [N, L]


# ---------- CRPS wrapper ----------
@gpu_memory_safe
def get_crps_loss_weighted_by_targets(
    samples: torch.Tensor,  # [N, L, S]
    targets: torch.Tensor,  # [N, L]
) -> torch.Tensor:
    """
    Reduce CRPS per-element loss [N, L] by mean over L per sample, then mean over N.
    Assumes you have a function `get_crps_loss_fine_grain_SORTED(samples, targets) -> [N, L]`.
    """
    samples = samples.double()
    targets = targets.double()
    crps_elem = get_crps_loss_fine_grain_SORTED(samples, targets)  # [N, L]
    return reduce_weighted_per_num_samples(crps_elem.unsqueeze(-1), targets=targets.unsqueeze(-1))
