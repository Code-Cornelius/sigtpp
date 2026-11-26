"""Extract the signature-degree ablation into a CSV + LaTeX table.

The degree-ablation runs write one fixed-width report per dataset under
``out/<dataset>/res_ablation/sigtpp_sig_degree_ablation_B100_*.txt``. Each row is
the winning config at one signature truncation level ``M`` (the ``sig_degree``
column), carrying the same bootstrap metric schema as the main final-test
reports (``<metric>_mean`` / ``<metric>_std``).

This script reshapes those per-degree rows into:

1. a tidy CSV (dataset, sig_degree, metric, mean_raw, mean_scaled);
2. a wide CSV (rows = dataset, columns = metric x degree, scaled means); and
3. a LaTeX table matching the paper's ablation layout (rows = dataset,
   column-groups = headline metrics, within-group = degrees, means only).

Per-metric scaling and decimal places are reused from ``_metric_format`` so the
ablation renders byte-for-byte consistently with the main per-loss tables.

Usage::

    python -c "import sys; sys.path.insert(0, 'src'); \\
        exec(open('test/paper_extra_experiments/extract_ablation_degree_tables.py').read())"
"""

import glob
import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.logger.init_logger import set_config_logging

if __name__ == "__main__":
    set_config_logging()
logger = logging.getLogger(__name__)

from config import ROOT_DIR
from test.paper_extra_experiments._metric_format import (
    DECIMAL_PLACES,
    SCALE_EXPONENTS,
    scale_value,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Datasets included in the ablation, keyed by the out/<dir> name. Value is the
# short display label used as the LaTeX row header.
ABLATION_DATASETS: Dict[str, str] = {
    "taxi": "TX",
    "stackoverflow": "SO",
    "hawkes_3x3": "H3",
}

# Headline metrics (LaTeX symbol, decimal metric key). Column order left->right.
HEADLINE_METRICS: List[Tuple[str, str]] = [
    (r"$\mathcal{E}$", "ED"),
    (r"$\WAS$", "W1"),
    (r"$\sigW$", "sigW_loword_notstd"),
    ("CRPS", "CRPS"),
]

# Degrees shown as columns within each metric group. The full set on disk is
# {2,3,4,5,6,8}; 8 (the sigtpp.yaml production degree) is left out for space.
DEGREES: List[int] = [2, 3, 4, 5, 6]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def find_latest_ablation_file(dataset_dir: str) -> Optional[str]:
    """Return the newest ``sig_degree_ablation_B100`` report for a dataset."""
    pattern = os.path.join(
        ROOT_DIR,
        "test",
        "paper_experiments",
        "out",
        dataset_dir,
        "res_ablation",
        "sigtpp_sig_degree_ablation_B100_*.txt",
    )
    matches = sorted(glob.glob(pattern))
    if not matches:
        logger.warning("no ablation file found for %r (pattern=%s)", dataset_dir, pattern)
        return None
    if len(matches) > 1:
        logger.info("%d ablation files for %r; using newest: %s", len(matches), dataset_dir, matches[-1])
    return matches[-1]


def parse_ablation_file(path: str, metric_keys: Sequence[str]) -> Dict[int, Dict[str, float]]:
    """Parse a fixed-width degree-ablation report.

    Returns ``{sig_degree: {metric_key: mean_value}}``. Column positions are read
    from the explicit ``MODEL ...`` header; only ``<metric>_mean`` columns and
    the ``sig_degree`` column are extracted.
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    header_tokens: Optional[List[str]] = None
    start_idx = 0
    for i, line in enumerate(lines):
        parts = line.split()
        if parts and parts[0] == "MODEL":
            header_tokens = parts[1:]
            start_idx = i + 1
            break
    if header_tokens is None:
        raise ValueError(f"No MODEL header found in {path!r}")

    col_index = {name: j for j, name in enumerate(header_tokens)}
    if "sig_degree" not in col_index:
        raise ValueError(f"No sig_degree column in {path!r}")

    out: Dict[int, Dict[str, float]] = {}
    for line in lines[start_idx:]:
        parts = line.split()
        if not parts:
            continue
        values = parts[1:]  # drop the MODEL run-name token
        try:
            degree = int(float(values[col_index["sig_degree"]]))
        except (IndexError, ValueError):
            continue
        row: Dict[str, float] = {}
        for metric in metric_keys:
            mean_col = f"{metric}_mean"
            if mean_col in col_index and col_index[mean_col] < len(values):
                try:
                    row[metric] = float(values[col_index[mean_col]])
                except ValueError:
                    row[metric] = float("nan")
            else:
                row[metric] = float("nan")
        out[degree] = row
    return out


# ---------------------------------------------------------------------------
# LaTeX rendering
# ---------------------------------------------------------------------------


def _fmt(value: float, metric: str) -> str:
    if pd.isna(value):
        return "--"
    scaled = scale_value(value, SCALE_EXPONENTS.get(metric))
    return f"{scaled:.{DECIMAL_PLACES.get(metric, 2)}f}"


def render_latex(
    data: Dict[str, Dict[int, Dict[str, float]]],
    dataset_labels: Dict[str, str],
    metrics: Sequence[Tuple[str, str]],
    degrees: Sequence[int],
) -> str:
    """Render the ablation table in the paper's grouped layout (means only)."""
    n_deg = len(degrees)
    # Alternate gray/white metric groups, matching the paper template.
    group_specs = []
    for gi in range(len(metrics)):
        shade = r">{\columncolor{gray!10}}r" if gi % 2 == 0 else "r"
        group_specs.append("*{%d}{%s}" % (n_deg, shade))
    colspec = "l @{\\hspace{0.8em}} " + " @{\\hspace{0.8em}} ".join(group_specs)

    def scale_label(metric_key: str) -> str:
        exp = SCALE_EXPONENTS.get(metric_key)
        return "" if exp is None else r" ($\times 10^{%d}$)" % exp

    lines: List[str] = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\renewcommand{\arraystretch}{1.05}")
    lines.append(r"\setlength{\tabcolsep}{3.5pt}")
    lines.append(
        r"\caption{Ablation over signature truncation level $M$. " r"Lower is better~$(\downarrow)$ for all metrics.}"
    )
    lines.append(r"\label{tab::ablation_M}")
    lines.append(r"\begin{adjustbox}{max width=\linewidth}")
    lines.append(r"\begin{tabular}{" + colspec + "}")
    lines.append(r"\toprule")

    header_cells = " & ".join(r"\multicolumn{%d}{c}{%s%s}" % (n_deg, sym, scale_label(key)) for sym, key in metrics)
    lines.append("& " + header_cells + r" \\")
    cmids = "".join(r"\cmidrule(lr){%d-%d}" % (2 + gi * n_deg, 1 + (gi + 1) * n_deg) for gi in range(len(metrics)))
    lines.append(cmids)

    deg_row = r"\multicolumn{1}{c}{$M$} & " + " & ".join(
        r"\multicolumn{1}{c}{%d}" % d for _ in metrics for d in degrees
    )
    lines.append(deg_row + r" \\")
    lines.append(cmids)

    row_items = list(data.items())
    for ri, (dataset_dir, per_degree) in enumerate(row_items):
        label = dataset_labels.get(dataset_dir, dataset_dir)
        cells = [_fmt(per_degree.get(d, {}).get(key, float("nan")), key) for _, key in metrics for d in degrees]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        if ri != len(row_items) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    metric_keys = [key for _, key in HEADLINE_METRICS]
    out_dir = os.path.join(ROOT_DIR, "test", "paper_extra_experiments", "out", "tables", "ablation")
    os.makedirs(out_dir, exist_ok=True)

    data: Dict[str, Dict[int, Dict[str, float]]] = {}
    tidy_rows: List[Dict[str, object]] = []
    for dataset_dir, label in ABLATION_DATASETS.items():
        path = find_latest_ablation_file(dataset_dir)
        if path is None:
            continue
        per_degree = parse_ablation_file(path, metric_keys)
        data[dataset_dir] = per_degree
        logger.info("%s (%s): degrees=%s", label, dataset_dir, sorted(per_degree))
        for degree, metrics_map in sorted(per_degree.items()):
            for metric, raw in metrics_map.items():
                tidy_rows.append(
                    {
                        "dataset": label,
                        "sig_degree": degree,
                        "metric": metric,
                        "mean_raw": raw,
                        "mean_scaled": scale_value(raw, SCALE_EXPONENTS.get(metric)),
                    }
                )

    # (1) tidy CSV — every degree on disk, nothing dropped.
    tidy_path = os.path.join(out_dir, "ablation_degree_tidy.csv")
    pd.DataFrame(tidy_rows).to_csv(tidy_path, index=False)
    logger.info("tidy CSV -> %s", tidy_path)

    # (2) wide CSV — rows=dataset, cols=metric_degree (scaled means, DEGREES only).
    wide_rows: List[Dict[str, object]] = []
    for dataset_dir, per_degree in data.items():
        row: Dict[str, object] = {"dataset": ABLATION_DATASETS[dataset_dir]}
        for _, key in HEADLINE_METRICS:
            for d in DEGREES:
                raw = per_degree.get(d, {}).get(key, float("nan"))
                row[f"{key}_M{d}"] = scale_value(raw, SCALE_EXPONENTS.get(key))
        wide_rows.append(row)
    wide_path = os.path.join(out_dir, "ablation_degree_wide.csv")
    pd.DataFrame(wide_rows).round(4).to_csv(wide_path, index=False)
    logger.info("wide CSV -> %s", wide_path)

    # (3) LaTeX table.
    latex = render_latex(data, ABLATION_DATASETS, HEADLINE_METRICS, DEGREES)
    tex_path = os.path.join(out_dir, "ablation_degree_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(latex + "\n")
    logger.info("LaTeX table -> %s", tex_path)

    print("\n" + latex)
    print(f"\nSaved: {tidy_path}\n       {wide_path}\n       {tex_path}")
