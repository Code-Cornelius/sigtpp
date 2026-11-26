"""Shared fixtures: small data sets in the data contract."""

import typing

import torch


def pack(sequences: typing.List[typing.List[float]]) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """Event times per sequence -> ``(N, L+1, 1)`` cumulative times with a zero anchor, constant padding, lengths."""
    lengths = torch.tensor([len(s) + 1 for s in sequences], dtype=torch.long)
    times = torch.zeros(len(sequences), int(lengths.max()), 1)
    for i, s in enumerate(sequences):
        if s:
            times[i, 1 : len(s) + 1, 0] = torch.tensor(s)
            times[i, len(s) + 1 :, 0] = s[-1]
    return times, lengths


def poisson_data(n: int = 64, rate: float = 2.0, horizon: float = 5.0, seed: int = 0, min_events: int = 2):
    """Poisson sequences on ``[0, horizon]`` with at least ``min_events`` events each."""
    g = torch.Generator().manual_seed(seed)
    sequences = []
    while len(sequences) < n:
        count = int(torch.poisson(torch.tensor([rate * horizon]), generator=g))
        if count >= min_events:
            sequences.append((torch.rand(count, generator=g).sort().values * horizon).tolist())
    return pack(sequences)
