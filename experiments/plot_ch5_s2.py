"""Figures for the Chapter 5 S2 study from results/ch5_s2/summary.csv.

Static figures for the dissertation (print): light surface, the first three slots of
the validated categorical palette (blue, orange, aqua: all-pairs safe), and a second
encoding (marker + line style) so detectors stay distinguishable in grayscale.

Usage:  python experiments/plot_ch5_s2.py --out results/ch5_s2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
DET = {   # series: (label, colour, marker, linestyle, x-dodge in veh, delay column)
    "full": ("Proposed (roadside only)", "#257de0", "o", "-", -0.8, "delay_s_median"),
    "feed_check": ("Feed check (reads CV feed), alarm at end of green", "#f47230", "s", "--",
                   0.0, "delay_s_median"),
    "feed_onset": ("Feed check, alarm at onset of green", "#00b894", "^", ":", 0.8,
                   "delay_onset_s_median"),
}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_detection(s: pd.DataFrame, out: Path) -> None:
    att = s[s.phantom > 0]
    demands = [d for d in ("peak", "offpeak") if d in set(att.demand)]
    thetas = sorted(att.theta.unique())
    fig, axes = plt.subplots(len(demands), len(thetas), figsize=(2.6 * len(thetas), 2.5 * len(demands)),
                             sharex=True, sharey=True, squeeze=False)
    ymax = np.nanmax(att.delay_s_median) / 60 if att.delay_s_median.notna().any() else 1
    ymax = max(ymax, 1.0)
    for i, dem in enumerate(demands):
        for j, th in enumerate(thetas):
            ax = axes[i, j]
            _style(ax)
            for det, (lab, col, mk, ls, dx, ycol) in DET.items():
                src = "feed_check" if det == "feed_onset" else det
                d = att[(att.demand == dem) & (att.theta == th) & (att.detector == src)].sort_values("phantom")
                y = d[ycol] / 60
                ax.plot(d.phantom + dx, y, color=col, marker=mk, linestyle=ls, linewidth=2,
                        markersize=6, markeredgecolor=SURFACE, markeredgewidth=1,
                        label=lab if (i, j) == (0, 0) else None)
                # undetected runs: mark detection rate below 1 next to the point
                for x, yy, r in zip(d.phantom + dx, y, d.detection_rate):
                    if r < 1 and np.isfinite(yy):
                        ax.annotate(f"{r:.0%}", (x, yy), textcoords="offset points",
                                    xytext=(4, 4), fontsize=7, color=INK2)
            ax.set_title(f"{dem}, penetration {th:.0%}", fontsize=9, color=INK)
            ax.set_ylim(0, max(ymax * 1.15, 1))
            if i == len(demands) - 1:
                ax.set_xlabel("phantom queue (veh)", fontsize=8, color=INK2)
            if j == 0:
                ax.set_ylabel("median detection delay (min)", fontsize=8, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3 if len(thetas) >= 4 else 1,
               frameon=False, fontsize=8, labelcolor=INK)
    fig.text(0.5, 0.005, "CQGI alone detected no attack (not shown). Percentages: share of "
             "runs detected, where below 100%.", ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93 if len(thetas) >= 3 else 0.82))
    fig.savefig(out / "fig_s2_detection_delay.png", dpi=220, facecolor=SURFACE)
    plt.close(fig)


def fig_harm(s: pd.DataFrame, out: Path) -> None:
    """Two separate panels (no dual axis): cycle-length ratio and queue ratio."""
    d = s[(s.detector == "full")]
    thetas = sorted(d.theta.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharex=True)
    for ax, col, title in ((axes[0], "cycle_len_ratio", "Cycle length during attack / normal"),
                           (axes[1], "queue_ratio", "Total queue during attack / normal")):
        _style(ax)
        for k, (dem, ls) in enumerate((("peak", "-"), ("offpeak", "--"))):
            dd = d[d.demand == dem].groupby("phantom")[col].mean()
            if len(dd):
                ax.plot(dd.index, dd.values, color="#257de0" if dem == "peak" else "#f47230",
                        marker="o" if dem == "peak" else "s", linestyle=ls, linewidth=2,
                        markersize=6, markeredgecolor=SURFACE, label=dem)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("phantom queue (veh)", fontsize=8, color=INK2)
    axes[0].set_ylabel("ratio (mean over penetration rates)", fontsize=8, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_s2_harm.png", dpi=220, facecolor=SURFACE)
    plt.close(fig)


def fig_prop2(s: pd.DataFrame, out: Path) -> None:
    d = s[(s.detector == "full") & (s.phantom > 0)].dropna(subset=["starved_e_mean", "starved_e_pred"])
    fig, ax = plt.subplots(figsize=(4.0, 3.6))
    _style(ax)
    for dem, col, mk in (("peak", "#257de0", "o"), ("offpeak", "#f47230", "s")):
        dd = d[d.demand == dem]
        ax.scatter(dd.starved_e_pred, dd.starved_e_mean, s=36, color=col, marker=mk,
                   edgecolors=SURFACE, linewidths=1.5, label=dem, zorder=3)
    lo = float(min(d.starved_e_pred.min(), d.starved_e_mean.min(), 0)) - 0.02
    hi = float(max(d.starved_e_pred.max(), d.starved_e_mean.max())) + 0.02
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("predicted excess (Prop. 2, measured green loss)", fontsize=8, color=INK2)
    ax.set_ylabel("measured mean excess $e_i$", fontsize=8, color=INK2)
    ax.set_title("Starved movements under S2", fontsize=9, color=INK)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_s2_prop2.png", dpi=220, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "ch5_s2"))
    args = ap.parse_args()
    out = Path(args.out)
    s = pd.read_csv(out / "summary.csv")
    fig_detection(s, out)
    fig_harm(s, out)
    fig_prop2(s, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
