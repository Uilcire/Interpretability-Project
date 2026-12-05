"""Figure: how often outside judges prefer the steered text over the unsteered one, per kind of push.

    .venv/bin/python -I src/litbench_judge_figure.py            # after src/litbench_judge_analysis.py

Reads results/litbench_judge/judge_steer.csv. Writes judge_preference.png and .pdf there. One row per push: the panel's
share with its 95% interval, and each judge as a small grey mark. The line at 50% is "no preference".
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = f"{os.environ.get('CS230_RESULTS', 'results')}/litbench_judge"
INK, INK2, GRID, SURFACE, GREY, BLUE, RED = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#8e8d88", "#2a78d6", "#e34948"
NAMES = {"mean_difference": "winners minus losers", "probe": "probe weights", "random 1": "random direction", "theme: Language errors": "language errors",
         "theme: Dialogue scenes": "dialogue scenes", "theme: Stakes and turns": "stakes and turns", "prompt_good": "instruction sentence, no push"}
GROUPS = [("The \"better story\" directions", ["mean_difference", "probe"]), ("Controls", ["random 1", "prompt_good"]),
          ("Themes", ["theme: Language errors", "theme: Dialogue scenes", "theme: Stakes and turns"])]


def main():
    T = pd.read_csv(f"{OUT}/judge_steer.csv")
    judges = [c[:-3] for c in T.columns if c.endswith("_lo") and c != "panel_lo"]
    rows = []
    for title, dirs in GROUPS:
        rows.append((title, None))
        for d in dirs:
            for r in T[T.direction == d].sort_values("scale").to_dict("records"):
                rows.append((NAMES[d] + ("" if d == "prompt_good" else f"  {r['scale']:+g}".replace("-", "−")), r))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(8.2, 0.33 * len(rows) + 1.1), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axvline(50, color=INK2, lw=0.9, zorder=1)
    ys, labels = [], []
    for i, (label, r) in enumerate(rows):
        y = len(rows) - 1 - i
        if r is None:
            ax.text(-1, y, label, color=INK, fontsize=9, fontweight="bold", va="center", ha="right")
            continue
        d = r
        col = BLUE if d["panel"] >= 0.5 else RED
        for j in judges:
            ax.plot([100 * d[j]], [y], "|", color=GREY, ms=7, mew=1.2, zorder=2)
        ax.plot([100 * d["panel_lo"], 100 * d["panel_hi"]], [y, y], color=col, lw=2, solid_capstyle="round", zorder=3)
        ax.plot([100 * d["panel"]], [y], "o", color=col, ms=6.5, mec=SURFACE, mew=1.2, zorder=4)
        ax.text(102, y, f"{100 * d['panel']:.0f}%", color=INK, fontsize=8.5, va="center", ha="left")
        ys.append(y); labels.append(label)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, color=INK2, fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%\nno preference", "75%", "100%"], color=INK2, fontsize=8)
    ax.set_xlabel("share of the 200 openings where the judges prefer the steered text\n(dot: at least two of three judges, with 95% interval; grey marks: each judge)", color=INK2, fontsize=8.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    fig.subplots_adjust(left=0.36, right=0.93, bottom=0.17, top=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/judge_preference.{ext}", dpi=200, facecolor=SURFACE)
    print(f"wrote {OUT}/judge_preference.png and .pdf")


if __name__ == "__main__":
    main()
