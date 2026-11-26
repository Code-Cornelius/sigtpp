import importlib

import pytest
import torch

from sigtpp_minimal.data import Dataset
from sigtpp_minimal.generator import SigTPP
from sigtpp_minimal.loss import SignatureLoss
from sigtpp_minimal.scaling import valid_mask
from sigtpp_minimal.train import energy_distance, evaluate, train

from .helpers import pack, poisson_data

train_module = importlib.import_module("sigtpp_minimal.train")  # the package exports a function named train


def _setup():
    torch.manual_seed(0)
    train_data = poisson_data(n=64, rate=2.0, horizon=5.0, seed=0, min_events=0)
    val_data = poisson_data(n=32, rate=2.0, horizon=5.0, seed=1, min_events=0)
    test_data = poisson_data(n=32, rate=2.0, horizon=5.0, seed=2, min_events=0)
    model = SigTPP(hidden_size=8).fit(*train_data, horizon=5.0)
    loss = SignatureLoss(degree=3).fit(*train_data, time_scaler=model.time_scaler)
    val_loss = SignatureLoss(degree=3).fit(*train_data, time_scaler=model.time_scaler).fit_target(*val_data)
    return model, loss, val_loss, Dataset(train_data, val_data, test_data, 5.0)


def test_train_returns_state_dict_and_history_of_right_lengths():
    model, loss, val_loss, data = _setup()
    state, history = train(model, loss, val_loss, data.val, steps=5, batch_size=8, eval_every=2, val_size=16)
    assert history["step"] == [0, 2, 4, 5]
    assert set(history) == {"step", "train_loss", "val_loss", "val_energy", "mean_events", "clamp_rate"}
    assert all(len(values) == 4 for values in history.values())
    assert set(state) == set(model.state_dict())
    assert all(0.0 <= rate <= 1.0 for rate in history["clamp_rate"])


def test_train_stops_after_patience_and_returns_the_lowest_energy_state(monkeypatch):
    model, loss, val_loss, data = _setup()
    scores, snapshots = iter([3.0, 2.0, 4.0, 5.0, 1.0]), []

    def scripted_energy(*args):
        snapshots.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(scores)

    monkeypatch.setattr(train_module, "energy_distance", scripted_energy)
    state, history = train(
        model, loss, val_loss, data.val, steps=20, batch_size=8, eval_every=2, val_size=16, patience=2
    )
    assert history["step"] == [0, 2, 4, 6]
    assert history["val_energy"] == [3.0, 2.0, 4.0, 5.0]
    assert all(torch.equal(state[k], snapshots[1][k]) for k in state)
    assert not all(torch.equal(state[k], snapshots[-1][k]) for k in state)


def test_energy_distance_uses_the_area_between_counting_paths():
    # One event at 1 vs none on [0, 3]: area |1 - 3| = 2 per cross pair, 0 within each sample.
    a, b = pack([[1.0], [1.0]]), pack([[], []])
    assert energy_distance(*a, *b, 3.0) == pytest.approx(2.0 * 2.0 / 9.0)


def test_energy_distance_ignores_extra_padding_columns():
    a, b = poisson_data(n=12, seed=3, min_events=0), poisson_data(n=9, rate=3.0, seed=4, min_events=0)
    times, lengths = a
    padded = torch.cat([times, times[:, -1:].expand(-1, 4, -1)], dim=1)
    assert energy_distance(padded, lengths, *b, 5.0) == pytest.approx(energy_distance(*a, *b, 5.0))


def test_energy_distance_matches_repo_estimator():
    repo_energy = pytest.importorskip("src.metrics.energy_distance_tpp").energy_distance_tpp
    a, b = poisson_data(n=12, seed=3, min_events=0), poisson_data(n=9, rate=3.0, seed=4, min_events=0)
    width = max(a[0].shape[1], b[0].shape[1]) - 1

    def nan_padded(times, lengths):  # (N, L+1, 1) contract -> (N, width, 1) event times, NaN after the last event
        events = times[:, 1:, 0]
        events = torch.where(valid_mask(lengths - 1, events.shape[1]), events, torch.full_like(events, float("nan")))
        return torch.nn.functional.pad(events, (0, width - events.shape[1]), value=float("nan")).unsqueeze(-1)

    expected = repo_energy(nan_padded(*a), nan_padded(*b), 5.0).item()
    assert energy_distance(*a, *b, 5.0) == pytest.approx(expected, rel=1e-5)


def test_evaluate_reports_every_metric_with_valid_ranges():
    model, loss, _, data = _setup()
    result = evaluate(model, loss, data, n=16)
    assert set(result) == {
        "test_sig_loss",
        "floor_sig_loss",
        "mean_events_gen",
        "mean_events_test",
        "count_w1",
        "cap_rate",
        "empty_rate",
    }
    assert result["count_w1"] >= 0.0 and 0.0 <= result["cap_rate"] <= 1.0 and 0.0 <= result["empty_rate"] <= 1.0
