"""Figure: how the model's own score of its new text moves with the size of the push, per direction.

    .venv/bin/python -I src/litbench_steering_figure.py            # after src/litbench_steering_analysis.py

Reads results/litbench_steering/effects.csv and analysis.json. Writes dose_response.png and dose_response.pdf there.
Two panels with one shared y axis: the three quality directions, and the four themes. Grey: the two random directions.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = f"{os.environ.get('CS230_RESULTS', 'results')}/litbench_steering"
INK, INK2, GRID, SURFACE, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#8e8d88"
LEFT = [("mean_difference", "winners minus losers", "#2a78d6"), ("probe", "probe weights", "#eb6834"), ("sae_probe", "SAE probe features", "#1baf7a")]
RIGHT = [("theme: Dialogue scenes", "dialogue scenes", "#008300"), ("theme: Stakes and turns", "stakes and turns", "#6250d6"),
         ("theme: Concrete physical detail", "concrete physical detail", "#e87ba4"), ("theme: Language errors", "language errors", "#e34948")]
JUDGE = "probe_new"


def main():
    E = pd.read_csv(f"{OUT}/effects.csv")
    A = json.load(open(f"{OUT}/analysis.json"))
    sizes = sorted(E[E.direction == "probe"].scale.unique())
    half = len(sizes) // 2
    pos = {c: float(i - half if c < 0 else i - half + 1) for i, c in enumerate(sizes)}      # even spacing, 0 in the middle
    ref = A["human"][JUDGE]["authors_winner_minus_loser"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True, facecolor=SURFACE)
    YLO = -3.4                                              # one point lies below this and is marked with its value
    for ax, series, title in [(axes[0], LEFT, "Three directions for \"a better story\""), (axes[1], RIGHT, "Four themes of SAE features")]:
        ax.set_facecolor(SURFACE)
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        ax.axvline(0, color=GRID, lw=0.8, zorder=1)
        ax.axhline(ref, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.text(pos[sizes[0]], ref + 0.08, "authors: winners minus losers", color=INK2, fontsize=8, ha="left", va="bottom")
        for d in ("random 1", "random 2"):
            g = E[E.direction == d].sort_values("scale")
            x = [pos[c] for c in g.scale]
            ax.plot(np.r_[x[:6], 0, x[6:]], np.r_[g[JUDGE][:6], 0, g[JUDGE][6:]], color=GREY, lw=1.4, zorder=2)
        ends = [[float(E[E.direction.isin(["random 1", "random 2"]) & (E.scale == sizes[-1])][JUDGE].mean()), "random (two directions)", GREY]]
        for d, label, col in series:
            g = E[E.direction == d].sort_values("scale")
            x = np.array([pos[c] for c in g.scale])
            y, lo, hi = g[JUDGE].to_numpy(), g[f"{JUDGE}_lo"].to_numpy(), g[f"{JUDGE}_hi"].to_numpy()
            xx, yy = np.r_[x[:6], 0, x[6:]], np.r_[y[:6], 0, y[6:]]
            ax.fill_between(xx, np.r_[lo[:6], 0, lo[6:]], np.r_[hi[:6], 0, hi[6:]], color=col, alpha=0.14, lw=0, zorder=2)
            ax.plot(xx, yy, color=col, lw=2, zorder=3)
            for xi, yi in zip(x, y):
                if yi < YLO:
                    ax.annotate(f"{yi:.1f} here".replace("-", "\u2212"), (xi + 0.05, YLO + 0.03), (xi + 1.0, YLO + 0.4), color=INK, fontsize=8, va="center",
                                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
            ax.plot(x, y, "o", color=col, ms=4.6, mec=SURFACE, mew=1, zorder=4)
            ends.append([y[-1], label, col])
        ends.sort()
        for i in range(1, len(ends)):                       # keep the end labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.27)
        for y, label, col in ends:
            ax.plot([pos[sizes[-1]] + 0.3], [y], "o", color=col, ms=4.6, clip_on=False, zorder=5)
            ax.text(pos[sizes[-1]] + 0.55, y, label, color=INK, fontsize=8.5, va="center", ha="left", clip_on=False)
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=8)
        ax.set_xticks([pos[c] for c in sizes] + [0])
        ax.set_xticklabels([f"{c:g}".replace("-", "\u2212") for c in sizes] + ["0"], fontsize=6.8)
        ax.set_xlim(pos[sizes[0]] - 0.5, pos[sizes[-1]] + 0.5)
        ax.set_ylim(YLO, 2.0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("size of the push (share of the typical activation length)")
    axes[0].set_ylabel("change in the model's own score of the new text\n(1 = spread between unsteered texts)")
    fig.subplots_adjust(left=0.07, right=0.87, bottom=0.13, top=0.9, wspace=0.42)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/dose_response.{ext}", dpi=200, facecolor=SURFACE)
    print(f"wrote {OUT}/dose_response.png and .pdf")


if __name__ == "__main__":
    main()
