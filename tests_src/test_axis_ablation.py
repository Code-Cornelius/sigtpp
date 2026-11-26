"""Unit tests for the torch-free one-axis ablation helpers.

``TrainingManager`` groups its in-memory grid rows into arms with these helpers,
tests each arm's validation winner and writes the per-arm report. The manager
glue itself is covered in ``test_nn/test_training_manager_unit.py``.
"""

import math
from typing import Any, Dict, List, Tuple

import pytest

from test.paper_experiments.axis_ablation import (
    AblationArm,
    ablation_report_rows,
    format_axis_value,
    resolve_ablation_axis,
    select_arm_winners,
    write_ablation_report,
)
from test.paper_experiments.training_helpers import load_experiment_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _grid(axis: str, runs: List[Tuple[str, Any, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Build ranked rows and ``config_by_model_name`` from ``(name, axis_value, score)``."""
    rows = []
    config_by_model_name = {}
    for name, value, score in runs:
        rows.append({"model_name": name, "metrics": {"val_norm_score": score}})
        config_by_model_name[name] = {"parameter_sets": {axis: value, "lr_gen": 1e-3}}
    return rows, config_by_model_name


def _winners(arms: List[AblationArm]) -> List[Tuple[Any, Any]]:
    return [(arm.value, arm.winner_name) for arm in arms]


def _line_for(text: str, needle: str) -> str:
    return next(line for line in text.splitlines() if needle in line)




# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_resolve_ablation_axis_returns_none_when_unset():
    assert resolve_ablation_axis({"parameter_sets": {"lr_gen": [1e-3]}}) is None


def test_resolve_ablation_axis_returns_swept_key():
    cfg = {
        "ablation_axis": " regression_loss_type ",
        "parameter_sets": {"regression_loss_type": ["mae", "mse"]},
    }
    assert resolve_ablation_axis(cfg) == "regression_loss_type"


@pytest.mark.parametrize(
    "cfg, match",
    [
        ({"ablation_axis": "regression_loss_type", "parameter_sets": {}}, "must name a non-empty list"),
        (
            {"ablation_axis": "regression_loss_type", "parameter_sets": {"regression_loss_type": []}},
            "must name a non-empty list",
        ),
        (
            {"ablation_axis": "regression_loss_type", "parameter_sets": {"regression_loss_type": "mae"}},
            "must name a non-empty list",
        ),
        ({"ablation_axis": "", "parameter_sets": {}}, "non-empty parameter name"),
        ({"sig_degree_ablation": True, "parameter_sets": {"sig_degree": [2]}}, "ablation_axis: sig_degree"),
    ],
)
def test_resolve_ablation_axis_invalid_config_raises(cfg, match):
    with pytest.raises(ValueError, match=match):
        resolve_ablation_axis(cfg)


@pytest.mark.parametrize(
    "config_path, axis",
    [
        ("poisson_three_marks/sigtpp_degree_ablation.yaml", "sig_degree"),
        ("poisson_three_marks/sigreg.yaml", "lambda_regression"),
    ],
)
def test_shipped_ablation_configs_resolve_their_axis(config_path, axis):
    assert resolve_ablation_axis(load_experiment_config(config_path)) == axis


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_select_arm_winners_picks_min_val_norm_score():
    # Each arm's best row is NOT its first row, so file order cannot pass this.
    rows, cfgs = _grid(
        "regression_loss_type",
        [
            ("mae_lr2", "mae", 0.90),
            ("mse_lr2", "mse", 0.70),
            ("mae_lr3", "mae", 0.40),
            ("mse_lr3", "mse", 0.20),
        ],
    )
    arms = select_arm_winners(rows, cfgs, "regression_loss_type", ["mae", "mse"])
    assert _winners(arms) == [("mae", "mae_lr3"), ("mse", "mse_lr3")]
    assert arms[1].winner_score == pytest.approx(0.20)


def test_select_arm_winners_keeps_yaml_order_and_numeric_values():
    # Regression: string-sorted keys put degree 10 before 2 and turned ints into floats.
    rows, cfgs = _grid("sig_degree", [("d10", 10, 0.1), ("d2", 2, 0.2), ("d3", 3, 0.3)])
    arms = select_arm_winners(rows, cfgs, "sig_degree", [2, 3, 10])
    assert _winners(arms) == [(2, "d2"), (3, "d3"), (10, "d10")]
    assert all(type(arm.value) is int for arm in arms)


def test_select_arm_winners_reads_value_from_cfg_not_run_name():
    # Regression: mark_loss_weight is left out of run names, so a name-based
    # parse gave every row the base YAML's first value and merged both arms.
    # Here the names carry no axis token at all; only the cfg tells them apart.
    rows, cfgs = _grid(
        "mark_loss_weight",
        [("run_a", 0.1, 0.30), ("run_b", 1.0, 0.10), ("run_c", 0.1, 0.20)],
    )
    arms = select_arm_winners(rows, cfgs, "mark_loss_weight", [0.1, 1.0])
    assert _winners(arms) == [(0.1, "run_c"), (1.0, "run_b")]


def test_select_arm_winners_handles_list_values():
    banks = [[0.5, 1.0, 2.0], [1.0, 4.0]]
    rows, cfgs = _grid(
        "weights",
        [("small", [0.5, 1.0, 2.0], 0.3), ("wide", [1.0, 4.0], 0.1)],
    )
    arms = select_arm_winners(rows, cfgs, "weights", banks)
    assert _winners(arms) == [([0.5, 1.0, 2.0], "small"), ([1.0, 4.0], "wide")]


def test_select_arm_winners_excludes_unrankable_rows():
    rows, cfgs = _grid(
        "sig_degree",
        [("ok", 2, 0.50), ("nan_score", 2, float("nan")), ("inf_score", 2, math.inf), ("no_score", 2, None)],
    )
    # Failed rows keep a numeric penalty score, so the error key must exclude them.
    rows.append({"model_name": "failed", "metrics": {"val_norm_score": 0.01, "error": "CUDA out of memory"}})
    cfgs["failed"] = {"parameter_sets": {"sig_degree": 2}}
    # A row with no recorded cfg (e.g. a failed config) cannot be assigned to an arm.
    rows.append({"model_name": "no_cfg", "metrics": {"val_norm_score": 0.02}})
    # Degree 3: every row failed, so the arm has no winner.
    rows.append({"model_name": "all_failed", "metrics": {"val_norm_score": 0.03, "error": "nan loss"}})
    cfgs["all_failed"] = {"parameter_sets": {"sig_degree": 3}}

    arms = select_arm_winners(rows, cfgs, "sig_degree", [2, 3])

    assert _winners(arms) == [(2, "ok"), (3, None)]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [(8, "8"), (1.125, "1.125"), ("exp", "exp"), (True, "True"), ([0.5, 1.0, 4.0], "[0.5,1.0,4.0]"), ("a b", "a_b")],
)
def test_format_axis_value_is_exact_and_whitespace_free(value, expected):
    assert format_axis_value(value) == expected


def test_report_has_one_row_per_arm_in_yaml_order(tmp_path):
    # Regression: a value the old name parser rounded (1.125 -> 1,13) was tested
    # but dropped from the report, and its arm showed NO_VALID_WINNER.
    arms = [
        AblationArm(value=1.125, winner_name="run_fine"),
        AblationArm(value=0.5, winner_name=None),
        AblationArm(value=2.0, winner_name="run_coarse"),
    ]
    test_rows = {
        "run_fine": {"metrics": {"W1_mean": 0.1234, "W1_std": 0.0056, "mark_ce": 1.5}},
        "run_coarse": {"metrics": {"W1_mean": 0.2, "W1_std": 0.01, "error": "model load failed"}},
    }
    rows = ablation_report_rows(arms, test_rows, "concentration_factor", ["W1", "mark_ce"])
    out = write_ablation_report(rows, tmp_path / "report.txt", "concentration_factor", ["W1", "mark_ce"])
    lines = out.read_text(encoding="utf-8").splitlines()

    header = lines[0].split()
    assert header[:5] == ["MODEL", "concentration_factor", "W1_mean", "W1_std", "mark_ce"]
    assert [line.split()[0] for line in lines[1:]] == [
        "run_fine",
        "NO_VALID_WINNER_concentration_factor_0.5",
        "run_coarse",
    ]

    fine = lines[1].split()
    assert fine[1] == "1.125"
    assert "0.1234" in fine and "0.0056" in fine and "1.5" in fine

    missing = lines[2]
    assert "nan" in missing and "no valid validation row" in missing
    # A failed test keeps the arm, with NaN metrics and the error message.
    failed = lines[3]
    assert "0.2" not in failed.split()[2:4]
    assert "nan" in failed and "model load failed" in failed


def test_report_marks_untested_winner():
    arms = [AblationArm(value="mae", winner_name="run_mae")]
    rows = ablation_report_rows(arms, {}, "regression_loss_type", ["W1"])
    assert rows[0]["metrics"]["error"] == "not evaluated on test"


def test_report_default_columns_match_final_test_metric_list(tmp_path):
    arms = [AblationArm(value=[0.5, 1.0], winner_name="run")]
    test_rows = {"run": {"metrics": {"W1_mean": 0.1, "W1_std": 0.01, "top3_mark_acc": 0.9}}}
    out = write_ablation_report(
        ablation_report_rows(arms, test_rows, "weights"),
        tmp_path / "report.txt",
        "weights",
    )
    text = out.read_text(encoding="utf-8")
    header = text.splitlines()[0].split()

    assert header[1] == "weights"
    for column in ("sigW_loword_notstd_mean", "hist_it_flat_mean", "W1_mean", "W1_std", "top3_mark_acc"):
        assert column in header
    assert "top3_mark_acc_mean" not in header
    assert _line_for(text, "run").split()[1] == "[0.5,1.0]"


def test_report_keeps_raw_small_values(tmp_path):
    arms = [AblationArm(value=2, winner_name="run")]
    test_rows = {"run": {"metrics": {"sigW_loword_notstd_mean": 2.5e-4, "sigW_loword_notstd_std": 1.0e-5}}}
    out = write_ablation_report(
        ablation_report_rows(arms, test_rows, "sig_degree", ["sigW_loword_notstd"]),
        tmp_path / "report.txt",
        "sig_degree",
        ["sigW_loword_notstd"],
    )
    line = _line_for(out.read_text(encoding="utf-8"), "run")
    assert "0.00025" in line
    assert "1e-05" in line
