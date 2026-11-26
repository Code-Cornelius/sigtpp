"""One-axis ablation: per-arm validation winners and their test report.

An ablation sweeps one ``parameter_sets`` key (the *axis*, set by
``ablation_axis`` in the config). Each value in that key's YAML list is an
*arm*. After the grid search, each arm's winner is its row with the lowest
``val_norm_score``; ``TrainingManager`` then tests every winner and writes one
report with a row per arm.

Arms are read from the exact cfg each run trained under
(``config_by_model_name``), never parsed back from run names: names drop and
round values, so a name-based parse can merge arms or mislabel them.

Pure, torch-free helpers so they stay unit-testable without a GPU.
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


from src.utils.result_helpers import write_result_rows_fixed_width
from test.paper_experiments.experiment_results import ExperimentResults


# Metrics to show by default, matching the normal final-test report order.
REPORT_METRICS = tuple(ExperimentResults.DISPLAY_METRICS + ExperimentResults.EXTRA_METRICS)

_SELECTION_COLUMN = "val_norm_score"


@dataclass
class AblationArm:
    """One value of the ablation axis and its validation winner, if any."""

    value: Any
    winner_name: Optional[str] = None
    winner_score: float = math.inf


def resolve_ablation_axis(cfg: Dict[str, Any]) -> Optional[str]:
    """Return the configured ablation axis, or ``None`` when no ablation is set.

    Raises early (before any training) when the axis is not a swept
    ``parameter_sets`` key, so a typo cannot waste a whole grid search.
    """
    if "sig_degree_ablation" in cfg:
        raise ValueError(
            "sig_degree_ablation was removed; use `ablation_axis: sig_degree` "
            "(or `ablation_axis: relative_sig_degree`)."
        )
    axis = cfg.get("ablation_axis")
    if axis is None:
        return None
    if not isinstance(axis, str) or not axis.strip():
        raise ValueError(f"ablation_axis must be a non-empty parameter name, got {axis!r}.")
    axis = axis.strip()
    values = cfg.get("parameter_sets", {}).get(axis)
    if not isinstance(values, list) or not values:
        raise ValueError(f"ablation_axis={axis!r} must name a non-empty list in parameter_sets.")
    if len(values) == 1:
        logger.warning("ablation_axis=%r has one value only; the ablation report will have one arm.", axis)
    return axis


def select_arm_winners(
    ranked_rows: Sequence[Dict[str, Any]],
    config_by_model_name: Dict[str, Dict[str, Any]],
    axis: str,
    axis_values: Sequence[Any],
) -> List[AblationArm]:
    """Return one arm per entry of ``axis_values``, in YAML order.

    ``ranked_rows`` must already carry ``val_norm_score`` (ranked over the whole
    grid, as in the saved validation tuning table). Failed rows, rows with a
    non-finite score and rows with no recorded cfg never win. An arm with no
    valid row keeps ``winner_name=None``.
    """
    arms = [AblationArm(value=value) for value in axis_values]
    for row in ranked_rows:
        name = row.get("model_name")
        metrics = row.get("metrics", {})
        if metrics.get("error"):
            continue
        score = metrics.get(_SELECTION_COLUMN)
        try:
            score = float(score)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        cfg = config_by_model_name.get(name)
        if cfg is None:
            logger.warning("Ablation: no cfg recorded for %r; row skipped.", name)
            continue
        value = cfg["parameter_sets"][axis]
        # Match by equality, not hashing: axis values may be lists (e.g. a
        # bandwidth bank), and the cfg holds the very objects from the YAML list.
        arm = next((arm for arm in arms if arm.value == value), None)
        if arm is None:
            logger.warning("Ablation: %s=%r of %r is not in the configured values; row skipped.", axis, value, name)
            continue
        if score < arm.winner_score:
            arm.winner_name = name
            arm.winner_score = score
    return arms


def format_axis_value(value: Any) -> str:
    """Render an axis value as one whitespace-free report cell."""
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(format_axis_value(item) for item in value) + "]"
    return "_".join(str(value).split())


def _report_metric_names(axis: str, report_metrics: Sequence[str]) -> List[str]:
    """Expand base metrics to the same output columns as ``ExperimentResults``."""
    metric_names: List[str] = [axis]
    for metric in report_metrics:
        if metric in ExperimentResults.NON_BOOTSTRAP_METRICS:
            metric_names.append(metric)
        else:
            metric_names.append(ExperimentResults._mean_key(metric))
            metric_names.append(ExperimentResults._std_key(metric))
    return metric_names


def ablation_report_rows(
    arms: Sequence[AblationArm],
    test_rows_by_name: Dict[str, Dict[str, Any]],
    axis: str,
    report_metrics: Sequence[str] = REPORT_METRICS,
) -> List[Dict[str, Any]]:
    """Build one report row per arm; arms with no winner or no test row show NaN."""
    rows: List[Dict[str, Any]] = []
    for arm in arms:
        cell = format_axis_value(arm.value)
        metrics: Dict[str, Any] = {axis: cell}
        if arm.winner_name is None:
            metrics["error"] = "no valid validation row"
            rows.append({"model_name": f"NO_VALID_WINNER_{axis}_{cell}", "metrics": metrics})
            continue

        test_metrics = dict(test_rows_by_name.get(arm.winner_name, {}).get("metrics", {}))
        if arm.winner_name not in test_rows_by_name:
            metrics["error"] = "not evaluated on test"
        elif test_metrics.get("error"):
            metrics["error"] = test_metrics["error"]
        else:
            for metric in report_metrics:
                if metric in ExperimentResults.NON_BOOTSTRAP_METRICS:
                    metrics[metric] = test_metrics.get(metric, float("nan"))
                else:
                    for key in (ExperimentResults._mean_key(metric), ExperimentResults._std_key(metric)):
                        metrics[key] = test_metrics.get(key, float("nan"))
        rows.append({"model_name": arm.winner_name, "metrics": metrics})
    return rows


def write_ablation_report(
    rows: Sequence[Dict[str, Any]],
    out_path: Path,
    axis: str,
    report_metrics: Sequence[str] = REPORT_METRICS,
) -> Path:
    """Write the per-arm report with raw mean/std columns."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metric_names = _report_metric_names(axis, report_metrics)
    write_result_rows_fixed_width(
        list(rows),
        ["MODEL"] + metric_names,
        str(out_path),
        metric_names,
        include_seed=False,
        align_error_header_left=True,
        preformatted_metric_names=[axis],
    )
    return out_path
