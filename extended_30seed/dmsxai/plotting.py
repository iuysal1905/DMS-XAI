"""
Manuscript figures (matplotlib). Every figure is saved as SVG and 600-dpi PNG.

Colour follows the optimizer, never its rank: the order below is fixed for
every figure. Lines also differ by marker / dash so that the figures remain
readable in greyscale print. Random search is drawn in neutral grey as the
reference baseline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATASET_LABELS, OPTIMIZERS

OPT_COLORS = {
    "QBPSO": "#257de0",
    "BPSO": "#f47230",
    "GA": "#00b894",
    "GWO": "#f2a600",
    "WOA": "#ee7fac",
    "DE": "#008a17",
    "RandomSearch": "#8a8a8a",
}
OPT_MARKERS = {"QBPSO": "o", "BPSO": "s", "GA": "^", "GWO": "D", "WOA": "v", "DE": "P", "RandomSearch": "x"}
OPT_DASH = {"QBPSO": "-", "BPSO": "--", "GA": "-.", "GWO": ":", "WOA": (0, (5, 1)), "DE": (0, (3, 1, 1, 1)),
            "RandomSearch": (0, (1, 1))}
OPT_LABELS = {"RandomSearch": "Random search"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def style():
    matplotlib.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "svg.fonttype": "none",
        "axes.axisbelow": True,
    })


def save(fig, out_dir: Path, name: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=600, bbox_inches="tight")


def _label(opt):
    return OPT_LABELS.get(opt, opt)


def _mean_sd_lines(ax, curves: Dict[str, np.ndarray], ylabel: str):
    for opt in [o for o in OPTIMIZERS if o in curves]:
        arr = curves[opt]
        x = np.arange(1, arr.shape[1] + 1)
        m, s = arr.mean(axis=0), arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros(arr.shape[1])
        ax.plot(x, m, color=OPT_COLORS[opt], linestyle=OPT_DASH[opt], linewidth=1.6,
                marker=OPT_MARKERS[opt], markevery=max(1, len(x) // 8), markersize=4.5,
                label=_label(opt))
        ax.fill_between(x, m - s, m + s, color=OPT_COLORS[opt], alpha=0.10, linewidth=0)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)


def convergence_figure(curves_by_dataset: Dict[str, Dict[str, np.ndarray]], out_dir: Path,
                       name: str = "Figure_convergence_fitness", ylabel: str = "Best-so-far fitness"):
    style()
    n = len(curves_by_dataset)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.0), squeeze=False)
    for ax, (ds, curves) in zip(axes[0], curves_by_dataset.items()):
        _mean_sd_lines(ax, curves, ylabel)
        ax.set_title(DATASET_LABELS.get(ds, ds))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(7, len(labels)), frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, out_dir, name)
    return fig


def selection_frequency_figure(freq_by_dataset: Dict[str, pd.DataFrame],
                               final_by_dataset: Dict[str, Sequence[str]], out_dir: Path,
                               name: str = "Figure_QBPSO_selection_frequency", n_runs: int | None = None):
    style()
    n = len(freq_by_dataset)
    heights = [max(2.2, 0.22 * int((f["Count"] > 0).sum()) + 0.8) for f in freq_by_dataset.values()]
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, max(heights)), squeeze=False)
    for ax, (ds, freq) in zip(axes[0], freq_by_dataset.items()):
        f = freq[freq["Count"] > 0].iloc[::-1]
        final = set(final_by_dataset.get(ds, []))
        colors = ["#257de0" if x in final else "#a9c9f0" for x in f["Feature"]]
        ax.barh(f["Feature"], f["Frequency"], color=colors, height=0.7, edgecolor="white", linewidth=1)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Selection frequency" + (f" ({n_runs} runs)" if n_runs else ""))
        ax.set_title(DATASET_LABELS.get(ds, ds))
        ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#257de0", label="In final subset"),
                        Patch(color="#a9c9f0", label="Not in final subset")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save(fig, out_dir, name)
    return fig


def test_distribution_figure(per_run: Dict[str, pd.DataFrame], refs: Dict[str, Dict[str, float]],
                             out_dir: Path, metric: str = "test_PR_AUC",
                             ylabel: str = "External-test PR-AUC (AP)",
                             name: str = "Figure_test_distribution"):
    """per_run[ds]: rows with optimizer + metric; refs[ds]: {"All features": v, "MI-6": v}"""
    style()
    n = len(per_run)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 3.1), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (ds, df) in zip(axes[0], per_run.items()):
        opts = [o for o in OPTIMIZERS if o in set(df["optimizer"])]
        data = [df.loc[df["optimizer"] == o, metric].to_numpy() for o in opts]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": TEXT, "linewidth": 1.2})
        for patch, o in zip(bp["boxes"], opts):
            patch.set_facecolor(OPT_COLORS[o])
            patch.set_alpha(0.35)
            patch.set_edgecolor(OPT_COLORS[o])
        for i, (o, vals) in enumerate(zip(opts, data), start=1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=9, color=OPT_COLORS[o],
                       edgecolor="white", linewidth=0.4, zorder=3)
        for (label, val), dash in zip(refs.get(ds, {}).items(), ["--", ":", "-."]):
            ax.axhline(val, color=MUTED, linestyle=dash, linewidth=1)
            ax.text(len(opts) + 0.45, val, label, va="center", ha="left", fontsize=7, color=MUTED)
        ax.set_xticks(range(1, len(opts) + 1))
        ax.set_xticklabels([_label(o) for o in opts], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(DATASET_LABELS.get(ds, ds))
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out_dir, name)
    return fig


def scatter_figure(points: Dict[str, pd.DataFrame], x: str, y: str, xlabel: str, ylabel: str,
                   out_dir: Path, name: str, annotate: Dict[str, str] | None = None,
                   group_col: str | None = None):
    style()
    n = len(points)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.0), squeeze=False)
    palette = ["#257de0", "#f47230", "#00b894"]
    for ax, (ds, df) in zip(axes[0], points.items()):
        if group_col:
            for c, (g, part) in zip(palette, df.groupby(group_col)):
                ax.scatter(part[x], part[y], s=14, color=c, edgecolor="white", linewidth=0.5,
                           label=str(g), alpha=0.9)
            ax.legend(frameon=False, loc="best")
        else:
            ax.scatter(df[x], df[y], s=14, color="#257de0", edgecolor="white", linewidth=0.5, alpha=0.9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(DATASET_LABELS.get(ds, ds))
        if annotate and ds in annotate:
            ax.text(0.03, 0.97, annotate[ds], transform=ax.transAxes, va="top", ha="left",
                    fontsize=8, color=TEXT)
    fig.tight_layout()
    save(fig, out_dir, name)
    return fig
