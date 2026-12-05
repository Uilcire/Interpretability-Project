"""Figures for the final report. Every plotted number is read from a result file; nothing is typed in.

    .venv/bin/python src/report_figures.py        # writes report/figures/fig*.pdf and fig*.png

  fig1_shuffle     pair accuracy after shuffling the text (results/litbench_shuffle_levels/ladder.csv, levels.json)
  fig2_steering    share of comparisons in which three LLM judges prefer the steered text (results/litbench_judge/judge_steer.csv)
  fig3_removal     refitted accuracy after removing vote directions (results/litbench_shared/erase.json)
  fig4_blind       is the upvoted story ahead on plot and on language, seen whole and seen blind (results/litbench_blind/balanced.json)

Colours: the first three slots of the chart palette (blue, orange, aqua), which pass the colour-blind checks for
any pair (scripts/validate_palette.py --pairs all), plus one grey for context. Marks carry the colour; text does not.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "report/figures"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985"
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
DOT = dict(markersize=6, markeredgecolor="white", markeredgewidth=1.0, linestyle="none", zorder=4)   # a white ring around every marker
WHISKER = dict(linewidth=1.3, zorder=3, solid_capstyle="round")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.pdf and .png")


def pct(v):
    return 100 * v


# ---------------------------------------------------------------- 1. the shuffle ladder
def fig_shuffle():
    L = pd.read_csv("results/litbench_shuffle_levels/ladder.csv").set_index("level")
    lv = json.load(open("results/litbench_shuffle_levels/levels.json"))
    orig = lv["sentences"]["models"]
    name = [k for k in orig if "original" in k.lower() and "sae" in k.lower()]
    print("   levels.json models:", list(orig.keys()))
    o = orig[name[0]]["test"] if name else None
    o_acc, o_lo, o_hi = (o["accuracy"], *o["ci95"]) if o else (L.original_sae.iloc[0], None, None)
    rows = [("Original text", o_acc, o_lo, o_hi, None)]
    for level, label in [("paragraphs", "Paragraphs in random order"), ("sentences", "Sentences in random order"),
                         ("words inside each sentence", "Words in random order\ninside each sentence"), ("all words", "All words in random order")]:
        r = L.loc[level]
        rows.append((label, r.shuffled_sae, r.shuffled_sae_lo, r.shuffled_sae_hi, r.original_sae_probe_on_shuffled))
    words = float(L.first_run_words.iloc[0])

    fig, ax = plt.subplots(figsize=(5.5, 2.15))
    ys = list(range(len(rows) - 1, -1, -1))
    for y, (label, acc, lo, hi, kept) in zip(ys, rows):
        up = y + (0.16 if kept is not None else 0)          # two marks in one row sit one above the other, so neither hides the other
        if lo is not None:
            ax.plot([pct(lo), pct(hi)], [up, up], color=BLUE, **WHISKER)
        ax.plot(pct(acc), up, "o", color=BLUE, **DOT)
        ax.text(pct(hi if hi is not None else acc) + 0.5, up, f"{pct(acc):.1f}", va="center", ha="left", fontsize=7.5, color=TEXT)
        if kept is not None:
            ax.plot(pct(kept), y - 0.16, "D", color=ORANGE, **{**DOT, "markersize": 5.2})
    ax.plot([], [], "o", color=BLUE, label="Probe refitted on that form of the text", **DOT)
    ax.plot([], [], "D", color=ORANGE, label="Original probe, not refitted", **{**DOT, "markersize": 5.2})
    for x, lab, ha in [(50, "chance", "left"), (pct(words), "word counts,\nno language model", "left")]:
        ax.axvline(x, color=GREY, linewidth=0.9, zorder=1)
        ax.text(x + 0.4, len(rows) - 0.45, lab, ha=ha, va="bottom", fontsize=7, color=TEXT2, linespacing=0.95)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) + 0.25)
    ax.set_xlim(48, 77.5)
    ax.set_xticks(range(50, 80, 5))
    ax.set_xticklabels([f"{t}%" for t in range(50, 80, 5)])
    ax.set_xlabel("Pair accuracy on the 4,373 test pairs (bars: 95% interval)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.6)
    save(fig, "fig1_shuffle")


# ---------------------------------------------------------------- 2. steering, by size of the push
def fig_steering():
    S = pd.read_csv("results/litbench_judge/judge_steer.csv")
    fig, ax = plt.subplots(figsize=(2.75, 2.3))
    ax.axhline(50, color=GREY, linewidth=0.9, zorder=1)
    ax.text(-0.245, 51.5, "no preference", ha="left", va="bottom", fontsize=7, color=TEXT2)
    m = S[S.direction == "mean_difference"].sort_values("scale")
    xs, ys = list(m.scale), list(pct(m.panel))
    k = sum(x < 0 for x in xs)
    ax.plot(xs[:k] + [0.0] + xs[k:], ys[:k] + [50.0] + ys[k:], color=BLUE, linewidth=1.6, zorder=2, solid_joinstyle="round")   # size 0 is the unsteered text itself
    for _, r in m.iterrows():
        ax.plot([r.scale, r.scale], [pct(r.panel_lo), pct(r.panel_hi)], color=BLUE, **WHISKER)
    ax.plot(xs, ys, "o", color=BLUE, label="Vote direction (winners minus losers)", **DOT)
    p = S[S.direction == "probe"]
    for _, r in p.iterrows():
        ax.plot([r.scale, r.scale], [pct(r.panel_lo), pct(r.panel_hi)], color=ORANGE, **WHISKER)
    ax.plot(p.scale, pct(p.panel), "D", color=ORANGE, label="Probe weights", **{**DOT, "markersize": 5.2})
    q = S[S.direction.str.startswith("random")]
    for _, r in q.iterrows():
        ax.plot([r.scale, r.scale], [pct(r.panel_lo), pct(r.panel_hi)], color=GREY, **WHISKER)
    ax.plot(q.scale, pct(q.panel), "s", color=GREY, label="Random direction", **{**DOT, "markersize": 5.2})
    top = m[m.scale == 0.2].iloc[0]
    ax.text(0.2, pct(top.panel_hi) + 2.5, f"{pct(top.panel):.1f}%", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xlim(-0.25, 0.44)
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2, 0.4])
    ax.set_xticklabels(["−0.2", "−0.1", "0", "+0.1", "+0.2", "+0.4"])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", labelsize=7.5, labelcolor=TEXT2)
    ax.set_xlabel("Size of the push\n(share of a typical activation's length)")
    ax.set_ylabel("Judges prefer the steered text")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, frameon=False, handletextpad=0.3, labelspacing=0.25)
    save(fig, "fig2_steering")


# ---------------------------------------------------------------- 3. removing the vote's directions
def fig_removal():
    E = json.load(open("results/litbench_shared/erase.json"))["A_vote_directions_removed"]
    vote = E["vote_test_accuracy_each_round"] + [E["vote_test_accuracy_after_all"]]
    J = E["judged_accuracy"]
    ks = sorted(J, key=int)
    print("   judged targets:", list(J[ks[0]]["vote_directions"].keys()))
    fig, ax = plt.subplots(figsize=(2.75, 2.3))
    x = list(range(len(vote)))
    ax.fill_between(x, [pct(v[1][0]) for v in vote], [pct(v[1][1]) for v in vote], color=BLUE, alpha=0.12, linewidth=0, zorder=1)
    ax.plot(x, [pct(v[0]) for v in vote], color=BLUE, linewidth=1.6, zorder=3)
    ax.plot([x[0], x[-1]], [pct(vote[0][0]), pct(vote[-1][0])], "o", color=BLUE, label="Vote", **DOT)
    ends = [("Vote", pct(vote[-1][0]))]
    for key, label, colour, marker in [("eight", "Eight plot questions (model-judged)", ORANGE, "D"), ("p31", "Clean language (model-judged)", AQUA, "s")]:
        xs = [int(k) for k in ks]
        acc = [J[k]["vote_directions"][key] for k in ks]
        for xi, a in zip(xs, acc):
            ax.plot([xi, xi], [pct(a[1][0]), pct(a[1][1])], color=colour, **{**WHISKER, "linewidth": 1.0, "alpha": 0.55})
        ax.plot(xs, [pct(a[0]) for a in acc], color=colour, linewidth=1.6, zorder=3)
        ax.plot(xs, [pct(a[0]) for a in acc], marker, color=colour, label=label, **{**DOT, "markersize": 5.2})
        ends.append((label, pct(acc[-1][0])))
    for label, v in ends:
        ax.text(20.7, v, f"{v:.1f}", va="center", ha="left", fontsize=7.5, color=TEXT)
    ax.text(-0.5, 50.8, "chance", ha="left", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xlim(-0.8, 23.2)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylim(50, 92)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_yticklabels(["50%", "60%", "70%", "80%", "90%"])
    ax.tick_params(axis="y", labelsize=7.5, labelcolor=TEXT2)
    ax.set_xlabel("Vote directions removed")
    ax.set_ylabel("Refitted pair accuracy")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, frameon=False, handletextpad=0.4, labelspacing=0.25)
    save(fig, "fig3_removal")


# ---------------------------------------------------------------- 4. the blind test
def fig_blind():
    W = json.load(open("results/litbench_blind/balanced.json"))["winner_has_more"]
    rows = [("Plot: judges read the whole story", W["for comparison, one order only: plot, full text"], GREY, "o"),
            ("Plot: judges read only an outline", W["plot, the eight together: OUTLINE ONLY"], BLUE, "o"),
            None,
            ("Language: judges read the whole story", W["for comparison, one order only: clean language, full text"], GREY, "o"),
            ("Language: judges read only\nscattered sentences", W["clean language: SENTENCES ONLY"], BLUE, "o")]
    fig, ax = plt.subplots(figsize=(5.5, 1.75))
    y, ticks, labels = len(rows) - 1, [], []
    for r in rows:
        if r is not None:
            label, d, colour, marker = r
            acc, lo, hi = d["among_sides"]
            ax.plot([pct(lo), pct(hi)], [y, y], color=colour, **WHISKER)
            ax.plot(pct(acc), y, marker, color=colour, **DOT)
            ax.text(pct(hi) + 0.4, y, f"{pct(acc):.1f}", va="center", ha="left", fontsize=7.5, color=TEXT)
            ticks.append(y)
            labels.append(label)
        y -= 0.62 if r is None else 1
    ax.plot([], [], "o", color=GREY, label="Whole story", **DOT)
    ax.plot([], [], "o", color=BLUE, label="Blind: one side of the story only", **DOT)
    ax.axvline(50, color=GREY, linewidth=0.9, zorder=1)
    ax.text(50.3, max(ticks) + 0.55, "chance", ha="left", va="bottom", fontsize=7, color=TEXT2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(min(ticks) - 0.6, max(ticks) + 0.95)
    ax.set_xlim(48, 73)
    ax.set_xticks([50, 55, 60, 65, 70])
    ax.set_xticklabels(["50%", "55%", "60%", "65%", "70%"])
    ax.set_xlabel("Share of pairs in which the upvoted story has more of it (bars: 95% interval)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.6)
    save(fig, "fig4_blind")


if __name__ == "__main__":
    fig_shuffle()
    fig_steering()
    fig_removal()
    fig_blind()
