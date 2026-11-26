"""Training loop and test-set evaluation. Nothing is loaded from or saved to disk."""

import copy
import typing

import torch

from .generator import SigTPP
from .loss import SignatureLoss
from .scaling import valid_mask


def _event_times(times: torch.Tensor, lengths: torch.Tensor, horizon: float, width: int) -> torch.Tensor:
    """``(N, L+1, 1)`` contract -> ``(N, width)`` event times: anchor dropped, missing events placed at ``horizon``."""
    events = times[:, 1:, 0]
    events = torch.where(valid_mask(lengths - 1, events.shape[1]), events, torch.full_like(events, horizon))
    return torch.nn.functional.pad(events, (0, width - events.shape[1]), value=horizon)


@torch.no_grad()
def energy_distance(
    times_a: torch.Tensor, lengths_a: torch.Tensor, times_b: torch.Tensor, lengths_b: torch.Tensor, horizon
) -> float:
    """Unbiased energy distance between two samples of sequences on ``[0, T]``, divided by ``T**2``.

    The distance between two sequences is the L1 area between their counting paths, ``sum_k |t_k - s_k|`` with
    missing events placed at T. Same estimator as ``src/metrics/energy_distance_tpp.py``. It can be slightly negative.
    """
    if times_a.shape[0] < 2 or times_b.shape[0] < 2:
        raise ValueError("Each sample needs at least two sequences.")
    horizon = float(horizon)
    width = max(times_a.shape[1], times_b.shape[1]) - 1
    a = _event_times(times_a, lengths_a, horizon, width)  # (Na, width)
    b = _event_times(times_b, lengths_b, horizon, width)  # (Nb, width)
    n_a, n_b = a.shape[0], b.shape[0]
    cross = torch.cdist(a, b, p=1).mean()
    within_a = torch.cdist(a, a, p=1).sum() / (n_a * (n_a - 1))  # the zero diagonal is left out of the mean
    within_b = torch.cdist(b, b, p=1).sum() / (n_b * (n_b - 1))
    return ((2.0 * cross - within_a - within_b) / horizon**2).item()


def train(
    model: SigTPP,
    loss: SignatureLoss,
    val_loss: SignatureLoss,
    val_data: typing.Tuple[torch.Tensor, torch.Tensor],
    *,
    steps: int,
    batch_size: int = 128,
    lr: float = 1e-3,
    eval_every: int = 50,
    val_size: int = 300,
    patience: typing.Optional[int] = None,
    clip: float = 0.1,
    seed: int = 0,
    progress: typing.Optional[typing.Callable] = None,
) -> typing.Tuple[typing.Dict[str, torch.Tensor], typing.Dict[str, typing.List[float]]]:
    """Minimise ``loss`` on free rollouts; return ``(best_state, history)``.

    The model and both losses must be fitted and on the same device. ``val_data`` is the validation
    ``(times, lengths)`` and ``val_loss`` a copy of ``loss`` with ``fit_target`` on it. At step 0 and every
    ``eval_every`` steps, ``val_size`` rollouts are drawn under fixed noise and scored with both. The energy distance to
    ``val_data`` selects the model: ``best_state`` is the ``state_dict`` with the lowest one. With ``patience`` set,
    training stops after ``patience`` evaluations in a row without a new lowest energy distance.

    ``history`` holds, per evaluation: ``step``, ``train_loss`` (mean since the last evaluation, NaN at step 0),
    ``val_loss``, ``val_energy``, ``mean_events`` and ``clamp_rate`` (share of decoder outputs at the upper clamp), the
    last two over the validation rollouts.

    Pass an iterable wrapper such as ``tqdm.auto.tqdm`` as ``progress`` to display training progress.
    """
    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    device = model.horizon.device
    rng_devices = [device] if device.type == "cuda" else []
    val_times, val_lengths = (x.to(device) for x in val_data)
    history = {key: [] for key in ("step", "train_loss", "val_loss", "val_energy", "mean_events", "clamp_rate")}
    best_value, best_state, waited = float("inf"), None, 0
    recent = []  # training losses since the last evaluation

    step_range = range(steps + 1)
    if progress is not None:
        step_range = progress(step_range)
    for step in step_range:
        if step % eval_every == 0 or step == steps:
            with torch.no_grad(), torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(seed + 1)
                scaled = model.rollout(batch_size=val_size)
                times, lengths = model.to_contract(scaled)
                energy = energy_distance(times, lengths, val_times, val_lengths, model.horizon)
                history["val_loss"].append(val_loss(times, lengths).item())
            history["step"].append(step)
            history["train_loss"].append(sum(recent) / len(recent) if recent else float("nan"))
            history["val_energy"].append(energy)
            history["mean_events"].append((lengths - 1).float().mean().item())
            history["clamp_rate"].append((scaled >= model.out_max).float().mean().item())
            recent = []
            if energy < best_value:  # NaN never improves
                best_value, waited = energy, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
                if patience is not None and waited >= patience:
                    break
        if step == steps:
            continue
        times, lengths = model(batch_size=batch_size)
        value = loss(times, lengths)
        optimiser.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), clip)
        optimiser.step()
        recent.append(value.item())
    if best_state is None:  # no validation score was below +inf (all NaN or +inf)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return best_state, history


@torch.no_grad()
def evaluate(model: SigTPP, loss: SignatureLoss, data, n: typing.Optional[int] = None) -> typing.Dict[str, float]:
    """Score ``n`` rollouts against ``data.test`` (default: the test size).

    ``test_sig_loss`` uses a copy of ``loss`` with its target fitted on the test set; ``floor_sig_loss`` applies the
    same copy to ``n`` training sequences, the loss of real data against real data. ``count_w1`` is the exact 1-D W1
    distance between event counts. ``floor_sig_loss`` is a reference value, not a lower bound.
    """
    device = model.horizon.device
    test_times, test_lengths = (x.to(device) for x in data.test)
    n = test_times.shape[0] if n is None else n
    if n > test_times.shape[0] or n > data.train[0].shape[0]:
        raise ValueError(f"n={n} exceeds the test or train size.")
    test_loss = copy.deepcopy(loss).fit_target(test_times, test_lengths)

    times, lengths = model.sample(batch_size=n)
    real_counts = (test_lengths[:n] - 1).float()
    gen_counts = (lengths - 1).float()
    return {
        "test_sig_loss": test_loss(times, lengths).item(),
        "floor_sig_loss": test_loss(data.train[0][:n].to(device), data.train[1][:n].to(device)).item(),
        "mean_events_gen": gen_counts.mean().item(),
        "mean_events_test": (test_lengths - 1).float().mean().item(),
        "count_w1": (gen_counts.sort().values - real_counts.sort().values).abs().mean().item(),
        "cap_rate": (lengths == int(model.max_events) + 1).float().mean().item(),
        "empty_rate": (lengths == 1).float().mean().item(),
    }
