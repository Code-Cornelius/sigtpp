import torch

from sigtpp_minimal.loss import to_signature_path
from sigtpp_minimal.scaling import LogDtScaler, PathScaler, valid_mask

from .helpers import pack, poisson_data


def test_log_dt_scaler_round_trip_recovers_waiting_times():
    times, lengths = poisson_data(n=32, min_events=1)
    scaler = LogDtScaler().fit(times, lengths)
    dts = times.diff(dim=1)[valid_mask(lengths - 1, times.shape[1] - 1)]
    assert torch.allclose(scaler.inverse(scaler(dts)), dts, atol=1e-5)


def test_log_dt_scaler_standardises_valid_waiting_times():
    times, lengths = poisson_data(n=64, min_events=1)
    scaler = LogDtScaler().fit(times, lengths)
    dts = times.diff(dim=1)[valid_mask(lengths - 1, times.shape[1] - 1)]
    scaled = scaler(dts)
    assert torch.isclose(scaled.mean(), torch.tensor(0.0), atol=1e-4)
    assert torch.isclose(scaled.std(unbiased=False), torch.tensor(1.0), atol=1e-4)


def test_log_dt_scaler_inverse_keeps_zero_waiting_times_nonnegative():
    times, lengths = pack([[0.0, 1.0, 3.0]])
    scaler = LogDtScaler().fit(times, lengths)
    dts = times.diff(dim=1)
    restored = scaler.inverse(scaler(dts))
    assert restored.shape == dts.shape and restored.dtype == torch.float32
    assert torch.allclose(restored, dts, atol=1e-6)
    below_zero = scaler.inverse(scaler(torch.zeros(1, 1, 1)) - 1.0)
    assert torch.all(below_zero >= 0.0)
    assert torch.allclose(below_zero, torch.zeros_like(below_zero))


def test_path_scaler_time_channel_has_mean_zero_and_unit_total_variation():
    times, lengths = poisson_data(n=64, min_events=0)
    scaler = LogDtScaler().fit(times, lengths)
    paths, counts = to_signature_path(times, lengths, scaler)
    path_scaler = PathScaler().fit(paths, counts)
    assert path_scaler.mean[1] == 0
    scaled = path_scaler(paths)
    assert scaled.shape == (paths.shape[0], paths.shape[1] + 1, 2) and scaled.dtype == torch.float32
    assert torch.isclose(scaled.diff(dim=1).abs().sum(dim=(1, 2)).mean(), torch.tensor(1.0), atol=1e-4)
