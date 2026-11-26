import math

import pytest
import torch

from sigtpp_minimal.signature import signature, signature_length


def _levels(sig: torch.Tensor, d: int, degree: int):
    out, start = [], 0
    for k in range(1, degree + 1):
        out.append(sig[..., start : start + d**k])
        start += d**k
    return out


def test_signature_length_matches_paper_sizes():
    assert signature_length(2, 4) == 30
    assert signature_length(2, 8) == 510


def test_single_segment_levels_are_scaled_tensor_powers():
    torch.manual_seed(0)
    dx = torch.randn(3, 2, dtype=torch.float64)
    paths = torch.stack([torch.zeros_like(dx), dx], dim=1)  # (3, 2, 2)
    sig = signature(paths, 4)
    assert sig.shape == (3, 30) and sig.dtype == torch.float64
    power = dx
    for k, level in enumerate(_levels(sig, 2, 4), start=1):
        assert torch.allclose(level, power / math.factorial(k))
        power = (power.unsqueeze(-1) * dx.unsqueeze(1)).flatten(1)


def test_constant_path_signature_is_zero():
    paths = torch.ones(2, 5, 2)
    assert torch.equal(signature(paths, 3), torch.zeros(2, signature_length(2, 3)))


def test_repeated_points_leave_signature_unchanged():
    torch.manual_seed(0)
    paths = torch.randn(4, 6, 2, dtype=torch.float64)
    repeated = torch.cat([paths[:, :3], paths[:, 2:3], paths[:, 3:], paths[:, -1:].expand(-1, 3, -1)], dim=1)
    assert torch.allclose(signature(paths, 5), signature(repeated, 5))


def test_level_two_follows_signatory_word_order():
    # Path (0,0) -> (1,0) -> (1,1): S^{12} = 1 and S^{21} = 0; words are row-major, last letter fastest.
    paths = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]], dtype=torch.float64)
    level2 = _levels(signature(paths, 2), 2, 2)[1]
    assert torch.allclose(level2, torch.tensor([[0.5, 1.0, 0.0, 0.5]], dtype=torch.float64))


def test_chen_identity_concatenation_equals_tensor_product():
    torch.manual_seed(1)
    d, degree = 2, 4
    first = torch.randn(3, 5, d, dtype=torch.float64)
    second = torch.randn(3, 4, d, dtype=torch.float64) + first[:, -1:] - 0.3
    second = torch.cat([first[:, -1:], second], dim=1)  # starts where first ends
    whole = torch.cat([first, second[:, 1:]], dim=1)
    a, b = _levels(signature(first, degree), d, degree), _levels(signature(second, degree), d, degree)
    expected = []
    for k in range(1, degree + 1):
        level = a[k - 1] + b[k - 1]
        for j in range(1, k):
            level = level + (a[j - 1].unsqueeze(-1) * b[k - j - 1].unsqueeze(1)).flatten(1)
        expected.append(level)
    assert torch.allclose(signature(whole, degree), torch.cat(expected, dim=1))


def test_signature_gradients_pass_gradcheck():
    torch.manual_seed(2)
    paths = torch.randn(2, 5, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p: signature(p, 3), (paths,))


def test_signature_rejects_bad_shapes():
    with pytest.raises(ValueError):
        signature(torch.zeros(3, 2), 2)
    with pytest.raises(ValueError):
        signature(torch.zeros(1, 3, 2), 0)
