import copy
import math

import pytest
import torch

from sigtpp_minimal.loss import SignatureLoss, to_signature_path
from sigtpp_minimal.scaling import LogDtScaler

from .helpers import pack, poisson_data


def test_to_signature_path_matches_worked_example():
    times, lengths = pack([[1.0, 3.0]])  # a = 1, b = 2; the default scaler is s(dt) = log(dt + 1e-8)
    path, counts = to_signature_path(times, lengths, LogDtScaler())
    expected = torch.tensor([[[math.log(1.0 + 1e-8), 1.0], [math.log(2.0 + 1e-8), 3.0]]])
    assert path.shape == (1, 2, 2) and path.dtype == torch.float32
    assert counts.tolist() == [2]
    assert torch.allclose(path, expected, atol=1e-6)


def test_padding_repeats_last_point_and_masks_before_the_log():
    times, lengths = pack([[1.0, 3.0], [2.0]])
    path, counts = to_signature_path(times, lengths, LogDtScaler())
    assert counts.tolist() == [2, 1]
    assert torch.equal(path[1, 1], path[1, 0])  # the repeated last point, not log(1e-8) = -18.4
    assert path[1, 1, 0] > -1.0


def test_zero_event_row_gives_zero_path_and_zero_signature():
    train_times, train_lengths = poisson_data(n=32, min_events=1)
    loss = SignatureLoss(degree=3).fit(train_times, train_lengths)
    times, lengths = pack([[], [1.0, 2.0]])
    path, counts = to_signature_path(times, lengths, loss.time_scaler)
    assert counts.tolist() == [0, 2] and torch.all(path[0] == 0)
    assert torch.all(loss._signatures(times, lengths)[0] == 0)


def test_extra_padding_columns_do_not_change_the_loss():
    times, lengths = poisson_data(n=64, min_events=0)
    loss = SignatureLoss(degree=3).fit(times, lengths)
    sample_t, sample_l = times[:16], lengths[:16]
    padded = torch.cat([sample_t, sample_t[:, -1:].expand(-1, 5, -1)], dim=1)
    assert torch.isclose(loss(sample_t, sample_l), loss(padded, sample_l), atol=1e-6)


def test_loss_on_own_training_data_is_about_zero():
    times, lengths = poisson_data(n=64, min_events=0)
    loss = SignatureLoss(degree=3).fit(times, lengths)
    assert loss(times, lengths).item() < 1e-6


def test_fit_target_changes_only_the_target():
    times, lengths = poisson_data(n=64, seed=0)
    other_times, other_lengths = poisson_data(n=64, seed=1)
    loss = SignatureLoss(degree=3).fit(times, lengths)
    refit = copy.deepcopy(loss).fit_target(other_times, other_lengths)
    assert torch.equal(refit.path_scaler.std, loss.path_scaler.std)
    assert not torch.equal(refit.sig_mean, loss.sig_mean)


def test_fit_target_floors_signature_std_below_1e_minus_7_only():
    times, lengths = poisson_data(n=64, seed=0)
    loss = SignatureLoss(degree=1).fit(times, lengths)
    # Two coordinates with std 7.1e-7 (kept) and 7.1e-8 (floored to 1).
    sigs = torch.tensor([[0.0, 0.0], [1e-6, 1e-7]], dtype=torch.float32)
    loss._signatures = lambda *_: sigs
    loss.fit_target(times, lengths)
    assert loss.sig_std.shape == (2,) and loss.sig_std.dtype == torch.float32
    assert loss.sig_std[0].item() == pytest.approx(1e-6 / math.sqrt(2), rel=1e-2)
    assert loss.sig_std[1].item() == 1.0


def test_repeated_padding_points_carry_no_gradient():
    # Detached padding: only the last valid point itself receives gradient, not its repeated copies.
    times, lengths = pack([[1.0, 3.0], [2.0]])
    times.requires_grad_(True)
    path, _ = to_signature_path(times, lengths, LogDtScaler())
    path[1, 1].sum().backward(retain_graph=True)  # row 1 has one event, so column 1 is a repeated copy
    assert times.grad is None or torch.all(times.grad == 0)
    path[1, 0].sum().backward(retain_graph=True)  # the last valid point does carry gradient
    assert times.grad[1, 1, 0] != 0
