import pytest
import torch

from sigtpp_minimal.generator import SigTPP

from .helpers import poisson_data

HORIZON = 5.0


def _fitted(seed: int = 0) -> SigTPP:
    torch.manual_seed(seed)
    times, lengths = poisson_data(n=64, rate=2.0, horizon=HORIZON, min_events=0)
    return SigTPP(hidden_size=8).fit(times, lengths, horizon=HORIZON)


def test_sample_shapes_dtypes_and_length_range():
    model = _fitted()
    times, lengths = model.sample(batch_size=16)
    width = int(model.max_events) + 1
    assert times.shape == (16, width, 1) and times.dtype == torch.float32
    assert lengths.shape == (16,) and lengths.dtype == torch.long
    assert int(lengths.min()) >= 1 and int(lengths.max()) <= width
    assert torch.equal(times[:, 0], torch.zeros(16, 1))


def test_valid_times_stay_within_horizon_and_padding_repeats_last_time():
    model = _fitted()
    times, lengths = model.sample(batch_size=32)
    for row, length in zip(times[:, :, 0], lengths):
        assert float(row[: int(length)].max()) <= HORIZON
        assert torch.all(row[int(length) :] == row[int(length) - 1])
        assert torch.all(row.diff() >= -1e-6)


def test_first_event_past_horizon_gives_length_one():
    model = _fitted()
    scaled = torch.full((3, int(model.max_events), 1), float(model.out_max))
    model.horizon.fill_(1e-3)  # every first waiting time exceeds it
    times, lengths = model.to_contract(scaled)
    assert torch.equal(lengths, torch.ones(3, dtype=torch.long))
    assert torch.all(times == 0)


def test_rollout_gives_every_parameter_a_gradient():
    model = _fitted()
    times, _ = model(batch_size=8)
    times.sum().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing


def test_load_state_dict_restores_buffers_without_data():
    model = _fitted(seed=1)
    fresh = SigTPP(hidden_size=8)
    assert not fresh.is_fitted
    fresh.load_state_dict(model.state_dict())
    assert fresh.is_fitted
    for name in ("elapsed_mean", "elapsed_std", "out_min", "out_max", "horizon", "max_events"):
        assert torch.equal(getattr(fresh, name), getattr(model, name))
    assert torch.equal(fresh.time_scaler.mean, model.time_scaler.mean)


def test_sampling_before_fit_raises():
    with pytest.raises(RuntimeError):
        SigTPP(hidden_size=8).sample(batch_size=2)
