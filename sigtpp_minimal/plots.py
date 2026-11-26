"""Seaborn diagnostics using the paper's fonts and inferno palette, with optional LaTeX."""

import shutil
import typing

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .scaling import valid_mask

# LaTeX labels when `latex` and `dvipng` are on PATH; Matplotlib's own text otherwise. Set False to force it off.
USE_LATEX = shutil.which("latex") is not None and shutil.which("dvipng") is not None
TARGET, MODEL = "Target", "SigTPP"
_PALETTE = sns.color_palette("inferno", 256)
TARGET_COLOR, MODEL_COLOR = _PALETTE[60], _PALETTE[170]


def apply_paper_style() -> None:
    """Use the conventions from paper_extra_experiments/_plot_style.py, kept standalone here."""
    sns.set()
    plt.rcParams.update({
        "text.usetex": USE_LATEX,
        "text.latex.preamble": r"\usepackage{amsfonts}\usepackage{amsmath}" if USE_LATEX else "",
        "font.weight": "bold",
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 14,
        "grid.alpha": 0.4,
        "grid.linewidth": 0.99,
    })


def _event_times(times: torch.Tensor, lengths: torch.Tensor) -> typing.List[np.ndarray]:
    """Event times of each sequence, zero start point excluded."""
    t = times[:, :, 0].detach().cpu().numpy()
    return [row[1 : int(n)] for row, n in zip(t, lengths.cpu())]


def _interarrival_times(times: torch.Tensor, lengths: torch.Tensor) -> typing.Tuple[np.ndarray, np.ndarray]:
    """Interarrival times (N, L) and their valid mask; include the first real interarrival time."""
    dts = times.diff(dim=1)[:, :, 0].detach().cpu().numpy()
    return dts, valid_mask(lengths - 1, dts.shape[1]).cpu().numpy()


def _autocorrelation(dts: np.ndarray, valid: np.ndarray, max_lag: int) -> typing.List[float]:
    """Correlation of interarrival times k apart, pooled over valid pairs within sequences."""
    out = []
    for lag in range(1, max_lag + 1):
        pair = valid[:, :-lag] & valid[:, lag:]
        x, y = dts[:, :-lag][pair], dts[:, lag:][pair]
        enough = x.size > 2 and x.std() > 0.0 and y.std() > 0.0
        out.append(float(np.corrcoef(x, y)[0, 1]) if enough else float("nan"))
    return out


def diagnostics(
    real_times: torch.Tensor,
    real_lengths: torch.Tensor,
    fake_times: torch.Tensor,
    fake_lengths: torch.Tensor,
    horizon: float,
    *,
    rate: typing.Optional[typing.Callable[[torch.Tensor], typing.Union[float, torch.Tensor]]] = None,
):
    """Compare target and generated paths in six panels. Optional rate(t) overlays the Poisson intensity."""
    apply_paper_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    sets = ((TARGET, TARGET_COLOR, real_times, real_lengths), (MODEL, MODEL_COLOR, fake_times, fake_lengths))
    events = {label: _event_times(t, l) for label, _, t, l in sets}
    interarrivals = {label: _interarrival_times(t, l) for label, _, t, l in sets}

    ax = axes[0, 0]
    for label, colour, _, _ in sets:
        for e in events[label][:10]:
            ax.step(np.r_[0.0, e, horizon], np.r_[np.arange(len(e) + 1), len(e)], where="post",
                    color=colour, alpha=0.35, linewidth=1.0, linestyle=":" if label == TARGET else "-")
    ax.set(title="Counting paths", xlabel="Cumulative Time", ylabel="Event Count", xlim=(0, horizon))

    ax = axes[0, 1]
    counts = {label: np.array([len(e) for e in events[label]]) for label in events}
    top = int(max(c.max() for c in counts.values()))
    for label, colour, _, _ in sets:
        sns.histplot(x=counts[label], bins=np.arange(top + 2) - 0.5, stat="probability",
                     color=colour, alpha=0.4, edgecolor="none", ax=ax)
    ax.set(title="Event Count Distribution", xlabel="Event Count", ylabel="Probability")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))

    ax = axes[0, 2]
    edges = np.linspace(0.0, horizon, 26)
    for label, colour, _, _ in sets:
        pooled = np.concatenate(events[label])
        if pooled.size:
            weights = np.full(pooled.size, 1.0 / (len(events[label]) * np.diff(edges)[0]))
            sns.histplot(x=pooled, weights=weights, bins=edges.tolist(), stat="count", element="step", fill=False,
                         color=colour, linewidth=2.0, linestyle=":" if label == TARGET else "-", ax=ax)
    if rate is not None:
        grid = torch.linspace(0.0, horizon, 501)
        values = torch.as_tensor(rate(grid)).expand_as(grid).detach().cpu().numpy()
        ax.plot(grid.numpy(), values, color="black", linestyle="--", linewidth=1.8, label=r"True $\lambda(t)$")
        ax.legend(frameon=False)
    ax.set(title="Intensity", xlabel="Time", ylabel="Intensity", xlim=(0, horizon))

    ax = axes[1, 0]
    logs = {label: np.log(d[v] + 1e-8) for label, (d, v) in interarrivals.items()}
    nonempty = [x for x in logs.values() if x.size]
    if nonempty:
        lo, hi = min(x.min() for x in nonempty), max(x.max() for x in nonempty)
        bins = np.linspace(lo - 0.5, hi + 0.5, 40) if hi == lo else np.linspace(lo, hi, 40)
        for label, colour, _, _ in sets:
            if logs[label].size:
                sns.histplot(x=logs[label], bins=bins, stat="density", color=colour,
                             alpha=0.4, edgecolor="none", ax=ax)
    ax.set(title="Interarrival Time Distribution", xlabel=r"Log interarrival time $\log(\tau + 10^{-8})$", ylabel="PDF")

    ax = axes[1, 1]
    target_interarrivals = interarrivals[TARGET][0][interarrivals[TARGET][1]]
    model_interarrivals = interarrivals[MODEL][0][interarrivals[MODEL][1]]
    if target_interarrivals.size and model_interarrivals.size:
        levels = np.linspace(0.01, 0.99, 199)
        target_q, model_q = np.quantile(target_interarrivals, levels), np.quantile(model_interarrivals, levels)
        top = max(float(target_q.max()), float(model_q.max()), 1e-8)
        ax.plot([0, top], [0, top], color="red", linestyle="--", linewidth=1.0)
        ax.scatter(target_q, model_q, s=5.0, color=MODEL_COLOR, rasterized=True)
        ax.set(xlim=(0, top), ylim=(0, top))
    else:
        ax.text(0.5, 0.5, "No events to compare", ha="center", transform=ax.transAxes)
    ax.set(title="Interarrival Time QQ Plot", xlabel="Target Quantiles", ylabel="Sampled Quantiles")

    ax = axes[1, 2]
    lags = np.arange(1, 6)
    for label, colour, _, _ in sets:
        sns.lineplot(x=lags, y=_autocorrelation(*interarrivals[label], 5), color=colour, marker="o", estimator=None,
                     linestyle=":" if label == TARGET else "-", linewidth=2.0, ax=ax)
    ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.4)
    ax.set(title=r"Interarrival times $\tau$", xlabel="Lags", ylabel="ACF", xticks=lags)

    target_label, model_label = (r"\textsc{Target}", r"\textsc{SigTPP}") if USE_LATEX else (TARGET, MODEL)
    handles = [Line2D([], [], color=TARGET_COLOR, linestyle=":", linewidth=2.0, label=target_label),
               Line2D([], [], color=MODEL_COLOR, linewidth=2.0, label=model_label)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=1.5)
    plt.close(fig)
    return fig


def plot_history(history: typing.Dict[str, typing.List[float]], target_lengths: typing.Optional[torch.Tensor] = None):
    """Show training and validation losses, the validation energy distance with the selected step, and generated
    event counts.

    ``target_lengths`` (the validation lengths, anchor included) adds the target mean event count.
    """
    apply_paper_style()
    fig, (loss_ax, energy_ax, count_ax) = plt.subplots(1, 3, figsize=(19, 4.5))
    step, energy = history["step"], np.asarray(history["val_energy"])
    loss_ax.plot(step, history["train_loss"], label="Train", color=TARGET_COLOR, linewidth=2.0)
    loss_ax.plot(step, history["val_loss"], label="Validation", color=MODEL_COLOR, linewidth=2.0)
    energy_ax.plot(step, energy, color=MODEL_COLOR, linewidth=2.0)
    if np.isfinite(energy).any():
        best = step[int(np.where(np.isfinite(energy), energy, np.inf).argmin())]
        for ax in (loss_ax, energy_ax):
            ax.axvline(best, color="black", linestyle="--", linewidth=1.2, label=f"Best step {best}")
        energy_ax.legend(frameon=False)
    loss_ax.set(title="Signature loss", xlabel="Training step", ylabel=r"$\mathcal{L}$", yscale="log")
    loss_ax.legend(frameon=False)
    energy_ax.set(title="Validation energy distance", xlabel="Training step", ylabel=r"$\mathrm{ED} / T^2$", yscale="log")
    count_ax.plot(step, history["mean_events"], label=MODEL, color=MODEL_COLOR, linewidth=2.0)
    if target_lengths is not None:
        count_ax.axhline((target_lengths - 1).float().mean().item(), label=TARGET, color=TARGET_COLOR,
                         linestyle=":", linewidth=2.0)
        count_ax.legend(frameon=False)
    count_ax.set(title="Generated event count", xlabel="Training step", ylabel=r"$\mathbb{E}[N(T)]$")
    count_ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    sns.despine(fig=fig)
    fig.tight_layout(pad=1.5)
    plt.close(fig)
    return fig
