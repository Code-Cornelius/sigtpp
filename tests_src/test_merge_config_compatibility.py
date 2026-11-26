"""Incoming experiment presets must use the current architecture/ablation APIs."""

from pathlib import Path

import yaml

from test.paper_experiments.axis_ablation import resolve_ablation_axis


CONFIGS = Path(__file__).resolve().parents[1] / "test/paper_experiments/configs"


def test_incoming_presets_preserve_signature_ablation_settings():
    for filename in (
        "sigtpp.yaml",
    ):
        assert resolve_ablation_axis(yaml.safe_load((CONFIGS / filename).read_text())) is None
    cfg = yaml.safe_load((CONFIGS / "sigtpp_degree_ablation.yaml").read_text())
    assert resolve_ablation_axis(cfg) == "sig_degree"
    # One sigreg preset sweeps both regression losses.
    cfg = yaml.safe_load((CONFIGS / "sigreg.yaml").read_text())
    assert cfg["version"] == "sigreg"
    assert cfg["parameter_sets"]["regression_loss_type"] == ["mae", "mse"]
