"""Make Poisson and Hawkes data, or load Taxi, in the unmarked data contract."""

import math
import pathlib
import random
import typing

import torch

Split = typing.Tuple[torch.Tensor, torch.Tensor]  # (times (N, L+1, 1), lengths (N,))

_TAXI_REVISION = "31af59ee1ae184b5b7abbf0094099b1172d66e2a"


class Dataset(typing.NamedTuple):
    """Splits on CPU and the horizon ``T``: events lie in ``[0, T]``."""

    train: Split
    val: Split
    test: Split
    horizon: float


def _cut(times: torch.Tensor, lengths: torch.Tensor, n: int) -> Split:
    """First ``n`` rows, with the time axis cut to the longest of them."""
    lengths = lengths[:n].clone()
    return times[:n, : int(lengths.max())].clone(), lengths


def _split_data(times: torch.Tensor, lengths: torch.Tensor, horizon: float, n_train: int, n_eval: int) -> Dataset:
    end_val = n_train + n_eval
    splits = [
        (times[:n_train], lengths[:n_train]),
        (times[n_train:end_val], lengths[n_train:end_val]),
        (times[end_val:], lengths[end_val:]),
    ]
    train, val, test = (_cut(t, l, n) for (t, l), n in zip(splits, (n_train, n_eval, n_eval)))
    return Dataset(train, val, test, horizon)


@torch.no_grad()
def make_inh_poisson(
    rate: typing.Callable[[torch.Tensor], typing.Union[float, torch.Tensor]],
    max_rate: float,
    *,
    horizon: float = 10.0,
    n_train: int = 1000,
    n_eval: int = 300,
    seed: int = 0,
) -> Dataset:
    """Sample independent Poisson sequences with time-dependent intensity ``rate(t)``.

    ``rate`` takes a CPU tensor of times and returns rates of the same shape, or a scalar. It must lie in
    ``[0, max_rate]`` throughout ``[0, horizon]``; sampled rates are checked. For example,
    ``lambda t: torch.where(t < 5, 1.0, 2.0)`` has ``max_rate=2`` on a horizon of 10.

    Draw homogeneous Poisson candidates, uniform on the horizon, then keep each with probability
    ``rate(t) / max_rate`` (thinning). No time grid, event cap, file access or global RNG change is needed.
    Empty sequences are kept. Train, validation and test have ``n_train``, ``n_eval`` and ``n_eval`` rows.
    """
    if not math.isfinite(horizon) or horizon <= 0 or not math.isfinite(max_rate) or max_rate <= 0:
        raise ValueError("horizon and max_rate must be finite and positive.")
    if n_train < 1 or n_eval < 1:
        raise ValueError("n_train and n_eval must be positive.")
    rng = torch.Generator().manual_seed(seed)
    n = n_train + 2 * n_eval
    counts = torch.poisson(torch.full((n,), max_rate * horizon, dtype=torch.float32), generator=rng).long()
    width = int(counts.max())
    candidates = torch.rand(n, width, generator=rng, dtype=torch.float32) * horizon
    rates = torch.as_tensor(rate(candidates), dtype=torch.float32)
    if rates.shape not in (torch.Size([]), candidates.shape):
        raise ValueError("rate(t) must return a scalar or a tensor with the shape of t.")
    if not torch.isfinite(rates).all() or (rates < 0).any() or (rates > max_rate).any():
        raise ValueError("rate(t) must be finite and lie between 0 and max_rate.")
    keep = (torch.arange(width).unsqueeze(0) < counts.unsqueeze(1)) & (
        torch.rand(n, width, generator=rng, dtype=torch.float32) * max_rate < rates
    )
    lengths = keep.sum(dim=1) + 1  # include the zero start point, not an event
    events = torch.where(keep, candidates, candidates.new_full((), horizon)).sort(dim=1).values
    times = torch.cat([torch.zeros(n, 1, 1, dtype=torch.float32), events.unsqueeze(-1)], dim=1)  # (N, M+1, 1)
    last = times[torch.arange(n), lengths - 1].unsqueeze(1)
    valid = torch.arange(width + 1).unsqueeze(0) < lengths.unsqueeze(1)
    times = torch.where(valid.unsqueeze(-1), times, last)
    return _split_data(times, lengths, horizon, n_train, n_eval)


def make_hawkes(
    baseline: typing.Sequence[float] = (0.5, 0.5, 0.5),
    adjacency: typing.Sequence[typing.Sequence[float]] = ((0.5, 0.1, 0.0), (0.1, 0.0, 0.0), (0.0, 0.0, 0.1)),
    decay: float = 1.0,
    *,
    horizon: float = 15.0,
    n_train: int = 1000,
    n_eval: int = 300,
    seed: int = 0,
) -> Dataset:
    """Simulate coupled exponential Hawkes processes, then merge their events without marks.

    Node i has intensity ``baseline[i] + sum_j adjacency[i][j] * decay * exp(-decay * (t - t_j))``,
    summed over past events of node j. ``adjacency[i][j]`` is the expected number of i-children of a j-event,
    as in the paper's Tick simulation. Each column must sum to less than 1 for this small helper.
    Ogata thinning starts with no past events at t=0, with no time grid, event cap, cache or Tick dependency.
    The defaults reproduce the paper's three-node parameters; the random samples differ from Tick's.
    """
    baseline = tuple(float(x) for x in baseline)
    adjacency = tuple(tuple(float(x) for x in row) for row in adjacency)
    k = len(baseline)
    if k == 0 or len(adjacency) != k or any(len(row) != k for row in adjacency):
        raise ValueError("adjacency must be square, with one row per baseline rate.")
    if any(not math.isfinite(x) or x < 0 for x in baseline + sum(adjacency, ())):
        raise ValueError("baseline and adjacency must be finite and nonnegative.")
    if any(sum(row[j] for row in adjacency) >= 1 for j in range(k)):
        raise ValueError("Each adjacency column must sum to less than 1.")
    if not math.isfinite(decay) or decay <= 0 or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("decay and horizon must be finite and positive.")
    if n_train < 1 or n_eval < 1:
        raise ValueError("n_train and n_eval must be positive.")
    rng = random.Random(seed)
    sequences = []
    for _ in range(n_train + 2 * n_eval):
        t, excitation, events = 0.0, [0.0] * k, []
        while True:
            upper = sum(baseline) + sum(excitation)  # intensities can only decay before the next event
            if upper == 0.0:
                break
            dt = rng.expovariate(upper)
            t += dt
            if t > horizon:
                break
            excitation = [x * math.exp(-decay * dt) for x in excitation]
            rates = [mu + x for mu, x in zip(baseline, excitation)]
            if rng.random() * upper < sum(rates):
                node = rng.choices(range(k), weights=rates, k=1)[0]
                events.append(t)
                excitation = [x + decay * row[node] for x, row in zip(excitation, adjacency)]
        sequences.append(events)
    lengths = torch.tensor([len(s) + 1 for s in sequences], dtype=torch.long)
    times = torch.zeros(len(sequences), int(lengths.max()), 1, dtype=torch.float32)
    for i, events in enumerate(sequences):
        if events:
            times[i, 1 : len(events) + 1, 0] = torch.tensor(events, dtype=torch.float32)
            times[i, len(events) + 1 :, 0] = events[-1]
    return _split_data(times, lengths, horizon, n_train, n_eval)


def _load_pt(path: pathlib.Path) -> Split:
    raw = torch.load(path)  # marks (inputs_marks) are ignored
    return raw["inputs"], raw["inputs_len"]


def _taxi_from_hub(split: str) -> Split:
    """Read every raw taxi event; ``load_data`` adds a separate zero start point."""
    from datasets import load_dataset  # lazy: only for this fallback

    samples = load_dataset("easytpp/taxi", revision=_TAXI_REVISION)[split]
    width = max(s["seq_len"] for s in samples) + 1  # one padded slot beyond the longest sequence
    times = torch.zeros(len(samples), width, 1)
    lengths = torch.zeros(len(samples), dtype=torch.long)
    for i, s in enumerate(samples):
        times[i, : s["seq_len"], 0] = torch.tensor(s["time_since_start"], dtype=torch.float32)
        times[i, s["seq_len"] :, 0] = float(s["time_since_start"][-1])  # padding repeats the last time
        lengths[i] = s["seq_len"]
    return times, lengths


def load_data(name: str, data_dir: str = "data", n_train: int = 1000, n_eval: int = 300) -> Dataset:
    """Make ``inh_poisson`` / ``hawkes_3x3`` in memory, or load ``taxi`` from ``data_dir`` / the Hub."""
    if name == "inh_poisson":
        return make_inh_poisson(lambda t: torch.where(t < 5.0, 1.0, 2.0), 2.0, n_train=n_train, n_eval=n_eval)
    if name == "hawkes_3x3":
        return make_hawkes(n_train=n_train, n_eval=n_eval)
    root = pathlib.Path(data_dir)
    if name == "taxi":
        splits = []
        for split in ("train", "validation", "test"):
            path = root / "easytpp" / "taxi" / f"{split}.pt"
            times, lengths = _load_pt(path) if path.exists() else _taxi_from_hub(split)
            # (N, L, 1) -> (N, L+1, 1): keep t1 (including t1=0) as an event after the zero start point.
            splits.append((torch.cat([times.new_zeros(times.shape[0], 1, 1), times], dim=1), lengths + 1))
        last = splits[0][0][torch.arange(splits[0][0].shape[0]), splits[0][1] - 1, 0]
        horizon = float(math.ceil(float(last.max())))  # no fixed horizon: ceil of the latest training time
    else:
        raise ValueError(f"Unknown dataset {name!r}.")
    train, val, test = (_cut(t, l, n) for (t, l), n in zip(splits, (n_train, n_eval, n_eval)))
    return Dataset(train, val, test, horizon)
