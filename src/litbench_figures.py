"""Figures for the LitBench results. Run after probe_litbench.py, baseline_litbench_text.py and litbench_structure.py.

    .venv/bin/python src/litbench_figures.py

fig7_litbench.png     test accuracy of every model, and of each fifth of the story on its own
fig8_story_shape.png  the ten feature families across the five parts of a story
fig9_few_numbers.png  accuracy against how many numbers describe a story, and the ten sets of the 100 strongest
                      features (needs litbench_families.py and litbench_probe_groups.py)
fig10_no_line_breaks.png  the same probes and the ten sets with line breaks removed (needs litbench_flat.py and
                      litbench_flat_groups.py)
fig11_themes.png      the ten themes (needs litbench_themes.py)
fig12_book_shape.png  themes and position probes from the start to the end of a long book, and the same probes on
                      Reddit stories (needs books_shape.py)
fig13_books_transfer.png  the Reddit probe on published books, and probes trained on the books (needs books_analysis.py)
fig14_token_scores.png  word-by-word scores: how much of a story must be read, where the gap is, and which kinds of
                      token carry it (needs litbench_tokens.py)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

blue, orange, gray, ink, muted, grid = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                     "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": grid, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight"})
R = json.load(open("results/litbench_probe/results.json"))
T = json.load(open("results/litbench_probe/text_baselines.json"))
K = json.load(open("results/litbench_probe/stacking.json"))
S = json.load(open("results/litbench_structure/results.json"))
t = lambda d: (100 * d["test"]["accuracy"], [100 * v for v in d["test"]["ci95"]])

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
rows = [("Length", t(R["length"]), gray), ("Length + sentiment + readability", t(R["length+sent+read"]), gray), ("Layout statistics", t(T["layout"]), gray),
        ("Word counts", t(T["words"]), gray), ("Layout + word counts", (100 * K["layout + words"]["test"], [100 * v for v in K["layout + words"]["ci95"]]), gray),
        ("SAE probe, middle three fifths", t(R["sae_middle"]), blue), ("SAE probe, whole story", t(R["sae_mean"]), blue), ("Dense probe, whole story", t(R["dense"]), orange)]
for i, (name, (v, ci), col) in enumerate(rows[::-1]):
    a.barh(i, v - 50, left=50, color=col, height=0.62)
    a.plot(ci, [i, i], color=ink, linewidth=1)
    a.text(ci[1] + 0.5, i, f"{v:.1f}", va="center", fontsize=8, color=ink)
a.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
a.set_xlim(50, 80)
a.set_xlabel("Test pairs with the winner picked (%)")
a.set_title("Which story got more upvotes?", loc="left")
a.grid(axis="y", visible=False)

parts = [t(S[f"part {p} alone"]) for p in range(1, 6)]
b.errorbar(range(1, 6), [v for v, _ in parts], yerr=[[v - ci[0] for v, ci in parts], [ci[1] - v for v, ci in parts]], color=blue, marker="o", markersize=4, linewidth=1.4, capsize=2)
whole = t(R["sae_mean"])[0]
b.axhline(whole, color=ink, linestyle="--", linewidth=1)
b.text(1, whole + 0.3, "whole story", fontsize=8, color=ink)
b.set_xticks(range(1, 6), ["first", "2nd", "3rd", "4th", "last"])
b.set_ylim(60, 76)
b.set_xlabel("Fifth of the story the probe sees")
b.set_title("One fifth on its own", loc="left")
for ext in ["png", "pdf"]:
    fig.savefig(f"results/figures/fig7_litbench.{ext}")
plt.close(fig)

F = pd.read_csv("results/litbench_structure/family_by_part.csv")
order = F[F.part == 1].sort_values("family").name.tolist()
short = {n: n.split(":")[0].replace(" (catch-all)", "") for n in order}
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
for ax, col, title, lim in [(axes[0], "average_level_sd", "Average level in each fifth", 0.36), (axes[1], "winner_minus_loser_sd", "Winner minus loser", 0.13)]:
    M = F.pivot(index="name", columns="part", values=col).loc[order].to_numpy()
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7, color=ink if abs(M[i, j]) < 0.6 * lim else "white")
    ax.set_xticks(range(5), ["first", "2nd", "3rd", "4th", "last"])
    ax.set_title(title + " (SD)", loc="left")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_yticks(range(len(order)), [short[n] for n in order])
for ext in ["png", "pdf"]:
    fig.savefig(f"results/figures/fig8_story_shape.{ext}")
plt.close(fig)
print("wrote results/figures/fig7_litbench.png and fig8_story_shape.png")

# ---- fig9: how few numbers the probe needs, and what the strongest features have in common
import os
if os.path.exists("results/litbench_families/probe_groups.csv"):
    by = pd.read_csv("results/litbench_families/probe_by_size.csv")
    top = pd.read_csv("results/litbench_families/top_n.csv")
    G = pd.read_csv("results/litbench_families/probe_groups.csv")
    names = json.load(open("results/litbench_families/probe_group_names.json"))
    pg = json.load(open("results/litbench_families/probe_groups.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw={"width_ratios": [1.1, 1]}, constrained_layout=True)
    q = top[top.features < 13000]
    a.fill_between(q.features, 100 * q.ci_low, 100 * q.ci_high, color=blue, alpha=0.12, linewidth=0)
    a.plot(q.features, 100 * q.test_accuracy, color=blue, marker="o", markersize=3.5, linewidth=1.4, label="Strongest single features")
    for model, label, col, mk, ls in [("cofire", "Families (co-firing)", orange, "s", "-"), ("pca", "PCA directions", muted, "^", "--"), ("random", "Random groups", gray, "v", ":")]:
        q = by[by.model == model]
        a.plot(q.K, 100 * q.test_accuracy, color=col, marker=mk, markersize=3.2, linewidth=1.2, linestyle=ls, label=label)
    allf = 100 * top[top.features > 13000].test_accuracy.iloc[0]
    a.axhline(allf, color=ink, linestyle="--", linewidth=1)
    a.text(5, allf + 0.4, "all 13,152 features", fontsize=8, color=ink)
    a.plot([pg["groups"]], [100 * pg["probe_on_group_scores"]["test_accuracy"]], marker="*", markersize=11, color=blue, markeredgecolor=ink, linestyle="none",
           label=f"{pg['groups']} sets of the top {pg['grouped_features']}")
    a.set_xscale("log")
    a.set_ylim(52, 76)
    a.set_xlabel("Numbers per story given to the probe")
    a.set_ylabel("Test pairs with the winner picked (%)")
    a.set_title("How few numbers are enough?", loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="lower right", borderaxespad=0.2)
    G = G.sort_values("winner_has_more_test").reset_index(drop=True)
    for i, r in G.iterrows():
        v = 100 * r.winner_has_more_test
        b.barh(i, v - 50, left=50, color=blue if r.favours == "winner" else orange, height=0.62)
        b.plot([100 * r.test_low, 100 * r.test_high], [i, i], color=ink, linewidth=1)
    b.axvline(50, color=ink, linewidth=0.8)
    b.set_yticks(range(len(G)), [f"{names[str(int(g))]['short']} ({n})" for g, n in zip(G.group, G.features)], fontsize=7.5)
    b.set_xlim(34, 64)
    b.set_xlabel("Test pairs where the winner has more of it (%)")
    b.set_title("Ten sets of the 100 strongest features", loc="left")
    b.grid(axis="y", visible=False)
    for ext in ["png", "pdf"]:
        fig.savefig(f"results/figures/fig9_few_numbers.{ext}")
    plt.close(fig)

# ---- fig10: the same probes with and without line breaks
if os.path.exists("results/litbench_flat/groups.csv"):
    FR = json.load(open("results/litbench_flat/results.json"))
    FG = pd.read_csv("results/litbench_flat/groups.csv").sort_values("winner_has_more_original").reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw={"width_ratios": [1, 1.1]}, constrained_layout=True)
    labels = ["SAE\nwhole", "Dense\nwhole"] + [f"{p}\nfifth" for p in ["1st", "2nd", "3rd", "4th", "Last"]]
    keys = ["sae", "dense"] + [f"sae part{p}" for p in range(1, 6)]
    for j, (form, col, name) in enumerate([("original", gray, "Original text"), ("flat", blue, "Line breaks removed")]):
        v = [100 * FR["models"][f"{form} {k}"]["test"]["accuracy"] for k in keys]
        ci = [[100 * x for x in FR["models"][f"{form} {k}"]["test"]["ci95"]] for k in keys]
        x = np.arange(len(keys)) + (j - 0.5) * 0.36
        a.bar(x, [q - 50 for q in v], bottom=50, width=0.34, color=col, label=name)
        for xi, c in zip(x, ci):
            a.plot([xi, xi], c, color=ink, linewidth=0.9)
    a.set_xticks(range(len(keys)), labels, fontsize=8)
    a.set_xlabel("Whole story, or one fifth of it alone (SAE probe)")
    a.set_ylim(50, 78)
    a.set_ylabel("Test pairs with the winner picked (%)")
    a.set_title("Same pairs, with and without line breaks", loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    a.grid(axis="x", visible=False)
    for i, r in FG.iterrows():
        b.plot([100 * r.winner_has_more_original, 100 * r.winner_has_more_flat], [i, i], color=muted, linewidth=1)
        b.plot(100 * r.winner_has_more_original, i, "o", color=gray, markersize=5)
        b.plot(100 * r.winner_has_more_flat, i, "o", color=blue, markersize=5)
    b.axvline(50, color=ink, linewidth=0.8)
    b.set_yticks(range(len(FG)), [f"{n} ({k})" for n, k in zip(FG.name, FG.features)], fontsize=7.5)
    b.set_xlim(34, 64)
    b.set_xlabel("Test pairs where the winner has more of it (%)")
    b.set_title("The ten feature sets (gray: original, blue: no line breaks)", loc="left", fontsize=8.5)
    b.grid(axis="y", visible=False)
    for ext in ["png", "pdf"]:
        fig.savefig(f"results/figures/fig10_no_line_breaks.{ext}")
    plt.close(fig)

# ---- fig11: themes, grouped by what the features fire on
if os.path.exists("results/litbench_features/themes.csv"):
    TH = pd.read_csv("results/litbench_features/themes.csv").sort_values("winner_has_more").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.6, 3.3), constrained_layout=True)
    for i, r in TH.iterrows():
        v = 100 * r.winner_has_more
        ax.barh(i, v - 50, left=50, color=blue if v > 50 else orange, height=0.6)
        ax.plot([100 * r.low, 100 * r.high], [i, i], color=ink, linewidth=1)
        ax.plot(100 * r.winner_has_more_no_line_breaks, i, "D", color="white", markeredgecolor=ink, markersize=4.5, zorder=3)
    ax.plot([], [], "D", color="white", markeredgecolor=ink, markersize=4.5, label="with line breaks removed")
    ax.axvline(50, color=ink, linewidth=0.8)
    ax.set_yticks(range(len(TH)), [f"{t} ({n})" for t, n in zip(TH.theme, TH.features)], fontsize=8)
    ax.set_xlim(34, 62)
    ax.set_xlabel("Test pairs where the winner has more of it (%)")
    ax.set_title("Themes among the probe's strongest features (number of features)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    for ext in ["png", "pdf"]:
        fig.savefig(f"results/figures/fig11_themes.{ext}")
    plt.close(fig)

# ---- fig12: the shape of a long book, and the same position probes on Reddit stories
if os.path.exists("results/books/arc.csv") and os.path.exists("results/books/reddit_parts.csv"):
    A = pd.read_csv("results/books/arc.csv")
    RP = pd.read_csv("results/books/reddit_parts.csv")
    SH = json.load(open("results/books/shape.json"))
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), constrained_layout=True)
    x = np.arange(1, 11)

    def lines(ax, group, pairs, where):
        for (name, label), col in zip(pairs, [blue, orange]):
            d = A[(A.group == group) & (A.measure == name)].sort_values("tenth")
            ax.fill_between(x, d.lo, d.hi, color=col, alpha=0.18, linewidth=0)
            ax.plot(x, d["mean"], color=col, marker="o", markersize=3.5, linewidth=1.6, label=label)
        ax.axhline(0, color=ink, linewidth=0.8)
        ax.set_xticks(x)
        ax.legend(frameon=False, fontsize=8, loc=where, handlelength=1.4)

    n_prose = int(A[A.group == "prose genres"].books.iloc[0])
    lines(axes[0, 0], "prose genres", [("Dialogue scenes", "Dialogue scenes"), ("Concrete physical detail", "Concrete physical detail")],
          "upper right")
    axes[0, 0].set_title(f"Fade across a book ({n_prose} long prose books)", loc="left")
    axes[0, 0].set_ylabel("Against the book's own mean\n(SDs of a passage)")
    lines(axes[0, 1], "prose genres", [("Stakes and turns", "Stakes and turns"), ("Summary-style telling", "Summary-style telling")],
          "upper left")
    axes[0, 1].set_title("Grow across a book", loc="left")
    lim = max(abs(v) for ax in axes[0] for v in ax.get_ylim())
    for ax in axes[0]:
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Tenth of the book")
    n_te = int(A[A.group == "test books"].books.iloc[0])
    lines(axes[1, 0], "test books", [("ending probe (test books)", "ending probe"), ("opening probe (test books)", "opening probe")],
          "upper center")
    axes[1, 0].set_title(f"Position probes on {n_te} held-out books", loc="left")
    axes[1, 0].set_xlabel("Tenth of the book")
    axes[1, 0].set_ylabel("Probe score against the\ntext's own mean")
    b = axes[1, 1]
    b.plot(RP.part, RP.ending_probe, color=blue, marker="o", markersize=3.5, linewidth=1.6, label="ending probe")
    b.plot(RP.part, RP.opening_probe, color=orange, marker="o", markersize=3.5, linewidth=1.6, label="opening probe")
    b.legend(frameon=False, fontsize=8, loc="upper center", handlelength=1.4)
    b.axhline(0, color=ink, linewidth=0.8)
    b.set_xticks(range(1, 6), ["first", "2nd", "3rd", "4th", "last"])
    b.set_ylim(axes[1, 0].get_ylim())
    b.set_xlabel("Fifth of the story")
    b.set_title("The same probes on Reddit stories", loc="left")
    for ext in ["png", "pdf"]:
        fig.savefig(f"results/figures/fig12_book_shape.{ext}")
    plt.close(fig)

# ---- fig13: published books. The Reddit probe does not carry over; length does most of the work
if os.path.exists("results/books/transfer.json") and os.path.exists("results/books/probe.json"):
    TR, PB = json.load(open("results/books/transfer.json")), json.load(open("results/books/probe.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.9), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.15]})
    rows = [("Book length", TR["length_log_tokens"], gray), ("Reddit SAE probe", TR["reddit_sae_probe"], blue), ("Reddit dense probe", TR["reddit_dense_probe"], orange)]
    for i, (name, v, col) in enumerate(rows[::-1]):
        s, ci = 100 * v["same_genre_similar_length"], [100 * c for c in v["same_genre_similar_length_ci"]]
        a.barh(i, s - 50, left=50, color=col, height=0.55)
        a.plot(ci, [i, i], color=ink, linewidth=1)
        a.plot(100 * v["same_genre"], i, "D", color="white", markeredgecolor=ink, markersize=4.5, zorder=3)
    a.text(100 * rows[0][1]["same_genre"] + 1.2, len(rows) - 1, "same genre,\nany length", fontsize=8, color=ink, va="center")
    a.axvline(50, color=ink, linewidth=0.8)
    a.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    a.set_xlim(40, 86)
    a.set_xlabel("Pairs of same-genre books of similar length\nwhere the liked book scores higher (%)")
    a.set_title("No retraining", loc="left")
    a.grid(axis="y", visible=False)
    rows = [("Genre", "genre", gray), ("Length + genre", "length + genre", gray), ("SAE features", "SAE features", blue),
            ("SAE + length + genre", "SAE features + length + genre", blue), ("Dense", "dense", orange), ("Dense + length + genre", "dense + length + genre", orange)]
    for i, (name, k, col) in enumerate(rows[::-1]):
        v, ci = 100 * PB[k]["weighted_f1"], [100 * c for c in PB[k]["weighted_f1_ci"]]
        b.barh(i, v - 40, left=40, color=col, height=0.6)
        b.plot(ci, [i, i], color=ink, linewidth=1)
        b.text(ci[1] + 0.6, i, f"{v:.1f}", va="center", fontsize=8, color=ink)
    b.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    b.set_xlim(40, 90)
    b.set_xlabel(f"Weighted F1 on {TR['probe_split']['test']} test books (%)")
    b.set_title("Probes trained on the books", loc="left")
    b.grid(axis="y", visible=False)
    for ext in ["png", "pdf"]:
        fig.savefig(f"results/figures/fig13_books_transfer.{ext}")
    plt.close(fig)

# ---- fig14: word-by-word scores. The winner is ahead a little everywhere; no kind of token carries the gap
if os.path.exists("results/litbench_tokens/position.csv"):
    PT = pd.read_csv("results/litbench_tokens/position.csv", dtype={"part": str})
    GT = pd.read_csv("results/litbench_tokens/gap_by_tenth.csv")
    KT = pd.read_csv("results/litbench_tokens/kinds_sae.csv")
    TK = json.load(open("results/litbench_tokens/results.json"))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.4, 3.1), constrained_layout=True, gridspec_kw={"width_ratios": [1.05, 1, 1.05]})
    for name, col, label in [("first N tokens", gray, "first N"), ("middle N tokens", blue, "middle N"), ("last N tokens", orange, "last N")]:
        d = PT[PT.reading == name]
        x = d.part.astype(int).to_numpy()
        a.fill_between(x, d.sae_lo, d.sae_hi, color=col, alpha=0.15, linewidth=0)
        a.plot(x, d.sae_acc, color=col, marker="o", markersize=3.5, linewidth=1.6, label=label)
    whole = TK["checks"]["accuracy_sum_of_token_pushes"]
    a.axhline(whole, color=ink, linestyle="--", linewidth=1)
    a.text(8, whole + 0.5, "whole story", fontsize=8, color=ink)
    a.set_xscale("log", base=2)
    a.set_xticks([8, 16, 32, 64, 128, 256, 512], ["8", "16", "32", "64", "128", "256", "512"])
    a.set_ylim(50, 76)
    a.set_xlabel("Tokens of each story that are read")
    a.set_ylabel("Test pairs with the winner ahead (%)")
    a.set_title("How much must be read?", loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    x = np.arange(1, 11)
    for k, col, label in [("sae", blue, "SAE probe"), ("dense", orange, "dense probe")]:
        d = GT[GT.score == k]
        whole_gap = (d.gap / d.gap_over_whole_story_gap).iloc[0]
        b.errorbar(x + (-0.08 if k == "sae" else 0.08), d.gap / whole_gap, yerr=[(d.gap - d.lo) / whole_gap, (d.hi - d.gap) / whole_gap], color=col,
                   marker="o", markersize=3.5, linewidth=1.4, capsize=1.5, label=label)
    b.axhline(1, color=ink, linestyle="--", linewidth=1)
    b.set_xticks(x, ["start"] + [""] * 8 + ["end"])
    b.set_ylim(0.4, 1.6)
    b.set_xlabel("Tenth of the story")
    b.set_ylabel("Gap between winner and loser\n(1 = the whole-story gap)")
    b.set_title("Where is the gap?", loc="left")
    b.legend(frameon=False, fontsize=8, loc="upper left")
    short = {"content word": "Content words", "function word": "Function words", "word piece (rest of a word)": "Word pieces", "sentence end (. ! ?)": "Sentence ends",
             "paragraph break": "Paragraph breaks", "other punctuation": "Other punctuation", "quotation mark": "Quotation marks",
             "name or capitalised word": "Names", "comma": "Commas", "other": "Other", "single line break": "Single line breaks"}
    KT = KT.sort_values("share_of_tokens_pct").reset_index(drop=True)
    for i, row in KT.iterrows():
        g = max(row.gap_pct_of_total, 0.1)
        c.plot([row.share_of_tokens_pct, g], [i, i], color=muted, linewidth=1, zorder=1)
        c.plot(row.share_of_tokens_pct, i, "o", color="white", markeredgecolor=ink, markersize=5, zorder=2, label="share of all tokens" if i == 0 else None)
        c.plot(g, i, "o", color=blue, markersize=5, zorder=3, label="share of the gap" if i == 0 else None)
    c.set_yticks(range(len(KT)), [short[k] for k in KT.kind])
    c.set_xscale("log")
    c.set_xlim(0.1, 60)
    c.set_xticks([0.1, 1, 10, 50], ["0.1", "1", "10", "50"])
    c.set_xlabel("Percent")
    c.set_title("Which kinds of token carry it?", loc="left")
    c.grid(axis="y", visible=False)
    c.legend(frameon=False, fontsize=8, loc="upper left")
    for ext in ["png", "pdf"]:
        fig.savefig(f"results/figures/fig14_token_scores.{ext}")
    plt.close(fig)
