"""Plot normalised score (GMRAE vs Deter) — average + all metrics on one axis, models as hue.

X-axis: Average (leftmost) then the metrics, grouped as path, marginal,
dependence and forecast.
Y-axis: Normalised score = geo-mean(model / deter) across datasets. Lower is better.

Reference: Armstrong & Collopy (1992), Fleming & Wallace (1986).

Usage::

    python -c "import sys; sys.path.insert(0, 'src'); exec(open('test/paper_extra_experiments/plot_relative_score_per_metric.py').read())" --results path/to/results.txt
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROOT_DIR
from test.paper_extra_experiments.extract_tables_bootstrap import (
    DATASET_DISPLAY_NAMES,
    SYNTHETIC_DATASETS,
    parse_results_file,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ROOT = Path(ROOT_DIR)
OUTPUT_DIR = ROOT / "test/paper_extra_experiments/out/figures"
LOG_SCALE = True

MAIN_MODELS = ["sigtpp", "vae", "ddpm", "wgan", "gamma"]
SETUPS = {
    "main": MAIN_MODELS,
}
OUTPUT_NAMES = {
    "main": "gmrae_per_metric_{split}.pdf",
}

MODEL_DISPLAY = {
    "sigtpp": r"\textsc{SigTPP}",
    "vae": r"\textsc{VAE}",
    "ddpm": r"\textsc{DDPM}",
    "wgan": r"\textsc{WGAN}",
    "gamma": r"\textsc{Gamma}",
}

METRIC_DISPLAY = {
    "ED": r"Energy $\mathcal{E}$",
    "W1": r"Wass. $\mathrm{W}_1$",
    "sigW_loword_notstd": r"$\mathrm{Sig\text{-}W}_1$",
    "hist_int_flat": r"Intensity $L_{\lambda}$",
    "hist_it_flat": r"I.T. $L_{\log(\tau)}$",
    "autocorr_it_short": r"Auto. $\mathrm{ACD}$",
    "corr": r"Corr. $\mathrm{PCD}$",
    "CRPS": "CRPS",
}
METRIC_GROUPS = [
    ["ED", "W1", "sigW_loword_notstd"],
    ["hist_int_flat", "hist_it_flat"],
    ["autocorr_it_short", "corr"],
    ["CRPS"],
]

AVG_LABEL = r"Average"
METRIC_LABEL_FONTSIZE = 20


def _geo_mean(values: pd.Series) -> float:
    """Geometric mean of strictly-positive values (NaNs ignored). Returns NaN if empty."""
    arr = values.dropna().to_numpy()
    if arr.size == 0:
        return float("nan")
    return float(np.exp(np.log(arr).mean()))


def _relative_scores(scores, models, datasets, splits, metrics=METRIC_DISPLAY):
    """Geo-mean ratio to Deter over datasets, per model, metric and split."""
    scores = scores.loc[scores["dataset"].isin(datasets)]
    if scores.duplicated(subset=["dataset", "model"]).any():
        raise ValueError("Relative scores require one held-out row per dataset and model")
    required_datasets = {model: datasets for model in models}
    records = []
    for metric in metrics:
        column = metric + "_mean"
        if column not in scores.columns:
            raise ValueError(f"Results file is missing {column}")
        pivot = scores.pivot(index="dataset", columns="model", values=column).reindex(
            index=sorted(datasets), columns=["deter", *models],
        )
        for model in models:
            expected = required_datasets[model]
            if not expected:
                raise ValueError(f"No comparable datasets for {model}")
            paired = pivot.loc[sorted(expected), [model, "deter"]].dropna()
            missing = sorted(expected.difference(paired.index))
            if missing:
                raise ValueError(f"Missing {metric} scores for {model} or Deter on {', '.join(missing)}")
            inputs = paired.to_numpy()
            if not np.isfinite(inputs).all() or (inputs <= 0).any():
                raise ValueError(f"Relative scores for {model}/{metric} require positive, finite input scores")
            ratios = paired[model] / paired["deter"]
            if not np.isfinite(ratios).all() or (ratios <= 0).any():
                raise ValueError(f"Relative scores for {model}/{metric} must be positive and finite")
            for split in splits:
                split_values = ratios
                if split != "all":
                    synthetic = split_values.index.isin(SYNTHETIC_DATASETS)
                    split_values = split_values[synthetic if split == "synthetic" else ~synthetic]
                records.append({"model": model, "metric": metric, "split": split,
                                "value": _geo_mean(split_values), "n": len(split_values)})
    return pd.DataFrame(records)


def plot_relative_scores(results_path, output_dir=OUTPUT_DIR, *, setup="main"):
    import matplotlib.pyplot as plt

    from test.paper_extra_experiments._plot_style import apply_paper_style

    with plt.rc_context({"font.family": "serif"}):
        apply_paper_style()
        plt.rcParams["font.family"] = "serif"
        _plot_setup(setup, results_path, output_dir)


def _plot_setup(setup, results_path, output_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns

    from test.paper_extra_experiments._plot_style import AXIS_LABEL_FONTSIZE, LEGEND_FONTSIZE, TICK_LABEL_FONTSIZE

    models = SETUPS[setup]
    splits = ["all", "synthetic", "real"] if setup == "main" else ["all"]
    scores = parse_results_file(
        results_path, valid_models=["deter", "score", "sigwgan"] + models, deduplicate_first=False,
    )
    datasets = set(DATASET_DISPLAY_NAMES)
    colour_models = MAIN_MODELS
    df_scores = _relative_scores(scores, models, datasets, splits)
    score_min = df_scores["value"].min()
    score_max = df_scores["value"].max()
    logger.info("Scored %s on %d datasets from %s", setup, len(datasets), results_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the ALL ranking for every split so bar order, legend and colours stay fixed.
    df_all = df_scores[df_scores["split"] == "all"]
    model_order_raw = df_all.groupby("model")["value"].apply(_geo_mean).sort_values().index
    model_order = [MODEL_DISPLAY[m] for m in model_order_raw]
    model_colours = dict(zip(colour_models, sns.color_palette("tab10", n_colors=len(colour_models))))
    palette = {MODEL_DISPLAY[m]: model_colours[m] for m in models}
    metric_order = [AVG_LABEL] + [METRIC_DISPLAY[m] for group in METRIC_GROUPS for m in group]
    # Grey dividers after Average and after each metric group.
    dividers = np.cumsum([1] + [len(group) for group in METRIC_GROUPS[:-1]]) - 0.5

    for split in splits:
        df = df_scores[df_scores["split"] == split].copy()
        df["Model"] = df["model"].map(MODEL_DISPLAY)
        df["Metric"] = df["metric"].map(METRIC_DISPLAY)

        # Per-model "Average" rows
        df_avg = (df.groupby("Model")["value"].apply(_geo_mean)
                  .rename("value").reset_index().assign(Metric=AVG_LABEL))
        df_plot = pd.concat([df_avg, df[["Model", "Metric", "value"]]], ignore_index=True)

        fig, ax = plt.subplots(figsize=(16, 3.4))

        sns.barplot(
            data=df_plot,
            x="Metric",
            y="value",
            hue="Model",
            hue_order=model_order,
            order=metric_order,
            palette=palette,
            ax=ax,
        )

        if LOG_SCALE:
            ax.set_yscale("log")
            ymin, ymax = min(0.01, score_min * 0.8), max(1.4, score_max * 1.2)
            ax.set_ylim(ymin, ymax)
            ticks = [0.01, 0.1, 1]
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{tick:g}" for tick in ticks])
            ax.minorticks_off()
        else:
            ax.set_ylim(0, max(1.12, score_max * 1.2))
        ax.axhline(1, color="#555555", linestyle=(0, (4, 3)), linewidth=1.4)
        ax.text(len(metric_order) - 0.55, 1.04 if LOG_SCALE else 1.01, r"\textsc{Deter} = 1",
                ha="right", va="bottom", fontsize=LEGEND_FONTSIZE, color="#444444")
        for divider in dividers:
            ax.axvline(divider, color="#BBBBBB", linewidth=1)
        ax.grid(False, which="both", axis="both")
        ax.grid(True, axis="y", which="major", color="#DDDDDD", linewidth=0.6)
        ax.set_axisbelow(True)

        ax.set_xlabel("", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Relative Score", rotation=0, ha="left", va="bottom",
                      fontsize=AXIS_LABEL_FONTSIZE)
        ax.yaxis.set_label_coords(-0.035, 1.01)
        ax.tick_params(axis="x", labelsize=METRIC_LABEL_FONTSIZE, length=0, pad=4)
        ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)
        # Share the header with the horizontal score label, just above the axes.
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            borderaxespad=0.0,
            ncol=len(models) if len(models) <= 6 else 5,
            frameon=False,
            fontsize=LEGEND_FONTSIZE,
            handlelength=1.4,
            handletextpad=0.4,
            columnspacing=1.2,
        )

        sns.despine()
        fig.tight_layout(pad=0.15)
        fig.canvas.draw()
        boxes = [label.get_window_extent() for label in ax.get_xticklabels()]
        if any(a.x1 > b.x0 for a, b in zip(boxes, boxes[1:])):
            logger.warning("Metric labels overlap in %s/%s; widen the figure", setup, split)
        out_path = output_dir / OUTPUT_NAMES[setup].format(split=split)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
        logger.info("Saved to %s", out_path)
        plt.close(fig)


def main():
    from src.logger.init_logger import set_config_logging

    parser = argparse.ArgumentParser(description="Plot held-out scores relative to Deter.")
    parser.add_argument("--results", type=Path, required=True, help="Path to the local held-out results file.")
    setup = "main"
    args = parser.parse_args()
    if not args.results.is_file():
        parser.error(f"Results file not found: {args.results}")
    set_config_logging()
    plot_relative_scores(args.results, setup=setup)


if __name__ == "__main__":
    main()
