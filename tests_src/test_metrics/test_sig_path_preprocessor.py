"""Parity tests for the extracted signature-path preprocessor."""

import pytest

pytest.importorskip("signatory")

import torch

from src.data_transformations.expscaler import ExpScaler, ScalingStrategy
from src.data_types.tppmetrics import DatasetSplitType, TPPMetrics, TPPMetricsConfig
from src.metrics.anchors.terminal_anchor_mode import TerminalAnchorMode
from src.metrics.sig_path_preprocessor import SigPathPreprocessor


def _scaler() -> ExpScaler:
    fitted = torch.tensor([[[0.5], [0.8]], [[0.4], [0.9]]], dtype=torch.float32)
    return ExpScaler(
        fitted,
        torch.tensor([2, 2]),
        concentration_factor=1.0,
        shift_param=1e-8,
        scaling_strategy=ScalingStrategy.NAIVE,
    )


def test_fit_transform_matches_callable_for_variable_lengths() -> None:
    paths = torch.tensor(
        [
            [[-1.0, 0.5], [0.1, 1.3], [0.8, 2.5]],
            [[-0.7, 0.4], [0.3, 1.3], [0.3, 1.3]],
        ],
        dtype=torch.float32,
    )
    lens = torch.tensor([3, 2], dtype=torch.long)
    preprocessor = SigPathPreprocessor(
        time_max=3.0,
        scaler_exp=_scaler(),
        terminal_anchor_mode=TerminalAnchorMode.FREE_ENDPOINT,
    )

    direct = preprocessor.fit_transform(paths, lens)
    called = preprocessor(paths, lens)

    assert direct.dtype == torch.float32
    assert direct.shape == (2, 4, 2)
    assert torch.allclose(direct, called)


def test_short_sequences_are_supported() -> None:
    paths = torch.tensor([[[0.25, 0.5], [0.25, 0.5]]], dtype=torch.float32)
    preprocessor = SigPathPreprocessor(time_max=2.0)
    transformed = preprocessor.fit_transform(paths, torch.tensor([1]))

    assert transformed.shape == (1, 3, 2)
    assert transformed.dtype == torch.float32
    assert torch.isfinite(transformed).all()


def test_tppmetrics_compute_all_uses_callable_preprocessor() -> None:
    torch.manual_seed(7)
    num_sequences = 6
    full_dts = 0.25 + torch.rand(num_sequences, 4, 1)
    reference = torch.cat(
        [torch.zeros(num_sequences, 1, 1), full_dts.cumsum(dim=1)], dim=1
    )
    reference_lens = torch.full((num_sequences,), 5, dtype=torch.long)
    scaler = ExpScaler(
        full_dts,
        torch.full((num_sequences,), 4, dtype=torch.long),
        concentration_factor=1.0,
        shift_param=1e-8,
        scaling_strategy=ScalingStrategy.NAIVE,
    )
    post_first = full_dts[:, 1:]
    cumulative = post_first.cumsum(dim=1)
    preprocessor = SigPathPreprocessor(time_max=5.0, scaler_exp=scaler)
    signature_reference = preprocessor.fit_transform(
        torch.cat([scaler(post_first), cumulative], dim=2),
        torch.full((num_sequences,), 3, dtype=torch.long),
    )
    metrics = TPPMetrics(
        reference,
        reference_lens,
        scaler,
        TPPMetricsConfig(
            time_max=5.0,
            energy_distance_sample_size=6,
            wasserstein_sample_size=6,
        ),
        signature_reference,
        preprocessor,
        split=DatasetSplitType.TRAIN,
    )
    conditional = post_first.unsqueeze(0).repeat(3, 1, 1, 1)

    result = metrics.compute_all_metrics(
        scaler(post_first),
        cumulative,
        scaler(post_first),
        cumulative,
        conditional,
        conditional,
        torch.full((num_sequences,), 3, dtype=torch.long),
    )

    assert 'sigW_loword_notstd' in result
    assert torch.isfinite(torch.tensor(list(result.values()))).all()
