"""The two result figures of the paper, drawn from the outputs of main_results.py and group_size.py.

    python analysis/figures.py

writes figures/online_accuracy.{pdf,png} (error per workload) and figures/group_size_sweep.{pdf,png}
(error versus group size). Static batching is drawn filled and solid, continuous batching hollow
and dashed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "0.6",
})

METHODS = ["token", "standalone", "jcalib"]
LABELS = {"token": "Token", "standalone": "Solo", "jcalib": "JCalib"}
COLORS = {"token": "#D55E00", "standalone": "#0072B2", "jcalib": "#009E73"}  # colorblind-safe (Wong)
MARKERS = {"token": "o", "standalone": "s", "jcalib": "^"}  # distinct markers stay readable in grayscale
WORKLOAD_LABELS = {"chat": "Chat", "longbench": "LongBench", "reasoning": "Reasoning", "synthetic": "Synthetic"}
REGIME_COLOR = "#4D4D4D"


def despine(ax, left: bool = False) -> None:
    for side in ("top", "right") + (("left",) if left else ()):
        ax.spines[side].set_visible(False)


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    print(f"Wrote {out_dir / name}.pdf and .png")


def plot_per_workload(results: dict, out_dir: Path) -> None:
    static, cb = results["static"]["per_workload"], results["continuous"]["per_workload"]
    workloads = [wl for wl in WORKLOAD_LABELS if wl in static]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    dy = 0.26
    for wi, wl in enumerate(workloads):
        for mi, m in enumerate(METHODS):
            y = wi + (mi - (len(METHODS) - 1) / 2.0) * dy
            ax.scatter([static[wl][m]], [y], s=36, color=COLORS[m], marker=MARKERS[m],
                       edgecolors="white", linewidths=0.6, zorder=4)
            ax.scatter([cb[wl][m]], [y], s=46, facecolors="none", marker=MARKERS[m],
                       edgecolors=COLORS[m], linewidths=1.5, zorder=5)
    for wi in range(1, len(workloads)):
        ax.axhline(wi - 0.5, color="0.92", lw=0.7, zorder=0)
    ax.set_yticks(range(len(workloads)))
    ax.set_yticklabels([WORKLOAD_LABELS[wl] for wl in workloads])
    ax.set_ylim(-0.55, len(workloads) - 0.45)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.85)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Normalized L1 distance to Shapley")
    ax.xaxis.grid(True, color="0.88", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3, color="0.6")
    despine(ax, left=True)

    method_handles = [Line2D([0], [0], marker=MARKERS[m], lw=0, markersize=6.5, color=COLORS[m],
                             markeredgecolor="white", markeredgewidth=0.6, label=LABELS[m]) for m in METHODS]
    regime_handles = [
        Line2D([0], [0], marker="o", color=REGIME_COLOR, lw=0, markersize=6.5, label="Static"),
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor=REGIME_COLOR,
               color=REGIME_COLOR, lw=0, markersize=6.5, markeredgewidth=1.4, label="CB"),
    ]
    legend = ax.legend(handles=method_handles, frameon=False, loc="upper right",
                       bbox_to_anchor=(1.005, 1.03), handletextpad=0.3, labelspacing=0.28)
    ax.add_artist(legend)
    ax.legend(handles=regime_handles, frameon=False, loc="upper right",
              bbox_to_anchor=(0.72, 1.03), handletextpad=0.3, labelspacing=0.28)
    fig.tight_layout(pad=0.2)
    save(fig, out_dir, "online_accuracy")


def plot_group_size(results: dict, out_dir: Path) -> None:
    sizes = results["group_sizes"]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for m in METHODS:
        ax.plot(sizes, results["static"][m], marker=MARKERS[m], ms=5.5, lw=1.4, color=COLORS[m], ls="-",
                markerfacecolor=COLORS[m], markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.plot(sizes, results["continuous"][m], marker=MARKERS[m], ms=5.5, lw=1.4, color=COLORS[m], ls="--",
                markerfacecolor="none", markeredgecolor=COLORS[m], markeredgewidth=1.4, zorder=3)
    ax.set_xlabel("Group size $n$")
    ax.set_ylabel("Normalized L1 distance to Shapley")
    ax.set_xlim(sizes[0] - 0.3, sizes[-1] + 0.3)
    ax.set_xticks(sizes)
    ax.set_ylim(0, 0.52)
    ax.grid(True, color="0.88", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color="0.6")
    despine(ax)

    method_handles = [Line2D([0], [0], marker=MARKERS[m], lw=2, color=COLORS[m],
                             markeredgecolor="white", markeredgewidth=0.5, label=LABELS[m]) for m in METHODS]
    regime_handles = [
        Line2D([0], [0], color=REGIME_COLOR, lw=1.6, ls="-", marker="o", ms=5, label="Static"),
        Line2D([0], [0], color=REGIME_COLOR, lw=1.6, ls="--", marker="o", ms=5, markerfacecolor="none", label="CB"),
    ]
    legend = ax.legend(handles=method_handles, frameon=False, loc="upper left",
                       bbox_to_anchor=(-0.01, 1.03), handletextpad=0.5, labelspacing=0.25)
    ax.add_artist(legend)
    ax.legend(handles=regime_handles, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.02),
              handletextpad=0.5, handlelength=2.4, labelspacing=0.25)
    fig.tight_layout(pad=0.2)
    save(fig, out_dir, "group_size_sweep")


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw the two result figures of the paper.")
    ap.add_argument("--main-results", default="results/main_results.json")
    ap.add_argument("--group-size", default="results/group_size.json")
    ap.add_argument("--output-dir", default="figures")
    args = ap.parse_args()
    out_dir = Path(args.output_dir)
    plot_per_workload(json.loads(Path(args.main_results).read_text()), out_dir)
    plot_group_size(json.loads(Path(args.group_size).read_text()), out_dir)


if __name__ == "__main__":
    main()
