import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
import torch

import sigtpp_minimal
import sigtpp_minimal.data as data_helpers
import sigtpp_minimal.plots as plots

from .helpers import pack


@pytest.mark.parametrize("folder", [".", "sigtpp_minimal"])
def test_demo_imports_refresh_cached_helpers_from_either_directory(monkeypatch, folder):
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root / "sigtpp_minimal" / "demo.ipynb").read_text(encoding="utf-8"))
    imports = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
    for module in (sigtpp_minimal, data_helpers):
        for name in ("make_hawkes", "make_inh_poisson"):
            monkeypatch.delattr(module, name)
    monkeypatch.chdir(root / folder)

    namespace = {}
    exec(compile("".join(imports["source"]), "demo imports", "exec"), namespace)

    assert Path.cwd() == root
    assert namespace["make_hawkes"] is data_helpers.make_hawkes
    assert namespace["make_inh_poisson"] is data_helpers.make_inh_poisson
    assert sigtpp_minimal.make_hawkes is data_helpers.make_hawkes


@pytest.mark.parametrize("kind", ["history", "diagnostics"])
def test_demo_figures_render_without_latex_when_disabled(monkeypatch, kind):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(plots, "USE_LATEX", False)
    with plt.rc_context({"text.usetex": True}):
        if kind == "history":
            figure = plots.plot_history({
                "step": [0, 1, 2],
                "train_loss": [float("nan"), 1.0, 0.8],
                "val_loss": [1.1, 0.9, 0.85],
                "val_energy": [0.3, 0.1, 0.2],
                "mean_events": [2.2, 2.5, 2.6],
            })
            expected_axes = 3
        else:
            times, lengths = pack([
                [0.0, 0.2, 0.8, 1.0, 1.8, 2.2, 2.5],
                [0.1, 0.4, 0.6, 1.5, 2.0, 2.7],
                [],
                [0.3, 0.9, 2.1],
            ])
            figure = plots.diagnostics(times, lengths, times, lengths, 3.0, rate=lambda t: torch.ones_like(t))
            expected_axes = 6

        figure.canvas.draw()
        assert len(figure.axes) == expected_axes
