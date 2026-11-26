"""Differentiable path signature in pure Torch.

The signature of a piecewise-linear path is the Chen product of its segment signatures, where a segment with increment
``dx`` has levels ``E_k = dx^{(x)k} / k!``. Segments are combined pairwise in a balanced tree, so a path of M points
needs about ``log2(M)`` batched Chen products instead of M sequential ones.

Levels are flattened in Signatory's order: level k holds the d**k words (i_1, ..., i_k) in row-major order, so the last
letter moves fastest.
"""

import typing

import torch

Levels = typing.List[torch.Tensor]  # level k at index k-1, shape (N, P, d**k)


def signature_length(channels: int, degree: int) -> int:
    """Number of coordinates in levels 1 to ``degree``."""
    return sum(channels**k for k in range(1, degree + 1))


def _outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``(N, P, d**i), (N, P, d**j) -> (N, P, d**(i+j))``, words of ``a`` first."""
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(start_dim=-2)


def _segment_levels(increments: torch.Tensor, degree: int) -> Levels:
    """Signatures of linear segments: ``E_k = E_{k-1} (x) dx / k``."""
    levels = [increments]
    for k in range(2, degree + 1):
        levels.append(_outer(levels[-1], increments) / k)
    return levels


def _chen(a: Levels, b: Levels) -> Levels:
    """Chen product, path ``a`` then path ``b``: ``C_k = sum_{j=0..k} A_j (x) B_{k-j}`` with ``A_0 = B_0 = 1``."""
    out = []
    for k in range(1, len(a) + 1):
        level = a[k - 1] + b[k - 1]
        for j in range(1, k):
            level = level + _outer(a[j - 1], b[k - j - 1])
        out.append(level)
    return out


def signature(paths: torch.Tensor, degree: int) -> torch.Tensor:
    """Signature of each path, levels 1 to ``degree`` concatenated.

    Args:
        paths: ``(N, M, d)`` points of piecewise-linear paths. Repeated points add nothing.
        degree: truncation level, at least 1.

    Returns:
        ``(N, signature_length(d, degree))`` with the dtype and device of ``paths``.
    """
    if paths.ndim != 3:
        raise ValueError(f"paths must be (N, M, d), got {tuple(paths.shape)}.")
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}.")
    n, m, d = paths.shape
    if m < 2:
        return paths.new_zeros(n, signature_length(d, degree))
    levels = _segment_levels(paths.diff(dim=1), degree)  # P = M - 1 segments
    while levels[0].shape[1] > 1:
        pairs = levels[0].shape[1] // 2
        merged = _chen([x[:, 0 : 2 * pairs : 2] for x in levels], [x[:, 1 : 2 * pairs : 2] for x in levels])
        if levels[0].shape[1] % 2:  # odd count: the last segment waits for the next round
            merged = [torch.cat([y, x[:, -1:]], dim=1) for x, y in zip(levels, merged)]
        levels = merged
    return torch.cat([x[:, 0] for x in levels], dim=1)
