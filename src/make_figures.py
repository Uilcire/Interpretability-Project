"""Report figures from the result files. Writes PNG (for the report) and PDF to results/figures/."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import HANNA_CRITERIA as C, spearman

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)

# Validated reference palette (light mode): slot 1 blue, slot 2 orange; neutrals for baselines.
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300, "savefig.bbox": "tight",
})

base = pd.read_csv("results/hanna_baselines.csv")
probe = pd.read_csv("results/hanna_probe.csv")
res = pd.concat([base, probe], ignore_index=True)
LABEL = {"length": "Length", "length+sent+read": "Length + sentiment\n+ readability", "source_identity": "Source identity\n(reference)",
         "dense_probe": "Dense probe\n(raw layer 12)", "sae_probe": "SAE probe", "sae_probe+length": "SAE probe\n+ length"}
COLOR = {"sae_probe": BLUE, "sae_probe+length": BLUE, "dense_probe": ORANGE}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png")
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")


def get(ev, model, crit, view):
    r = res[(res["eval"] == ev) & (res.model == model) & (res.criterion == crit) & (res["view"] == view)]
    return None if r.empty else r.iloc[0]


# Figure 1: Engagement, every model, three views.
order = ["length", "length+sent+read", "source_identity", "dense_probe", "sae_probe", "sae_probe+length"]
views = [("test_15_prompts", "all", "Test set, all stories"), ("test_15_prompts", "system", "Test set, system stories only"),
         ("cv_96_prompts", "human", "Cross-validation, human stories only")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, (ev, view, title) in zip(axes, views):
    for k, m in enumerate(order):
        r = get(ev, m, "Engagement", view)
        if r is None:
            continue
        c = COLOR.get(m, GRAY)
        ax.plot([r.ci_low, r.ci_high], [k, k], color=c, lw=2, solid_capstyle="round")
        ax.plot(r.spearman, k, "o", ms=6, color=c, mec="white", mew=1.2)
        ax.annotate(f"{r.spearman:.2f}", (r.ci_high, k), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8)
    ref = get(ev, "length", "Engagement", view)
    ax.axvline(ref.spearman, color=GRAY, lw=0.8, ls=(0, (3, 3)))
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Spearman with mean rating")
    ax.set_xlim(-0.35, 0.85)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(order)), [LABEL[m] for m in order])
axes[0].invert_yaxis()
fig.suptitle("HANNA Engagement: probes against baselines (95% intervals by prompt; dashed line = length)", x=0.0, ha="left", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "fig1_engagement_models")

# Figure 2: all six criteria, SAE probe against length, test set and cross-validation.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, (ev, title) in zip(axes, [("test_15_prompts", "Test set (15 prompts)"), ("cv_96_prompts", "Cross-validation (96 prompts)")]):
    for k, crit in enumerate(C):
        for off, m, c, lab in [(-0.14, "length", GRAY, "Length"), (0.14, "sae_probe", BLUE, "SAE probe")]:
            r = get(ev, m, crit, "all")
            ax.plot([r.ci_low, r.ci_high], [k + off] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(r.spearman, k + off, "o", ms=5.5, color=c, mec="white", mew=1.1, label=lab if k == 0 else None)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Spearman, all stories")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(C)), C)
axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper right", ncol=2, fontsize=8, bbox_to_anchor=(1.0, 1.06))
fig.tight_layout()
save(fig, "fig2_all_criteria")

# Figure 3: predicted against actual Engagement on the test set.
p = pd.read_csv("results/hanna_engagement_test_predictions.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, col, title in [(axes[0], "length", "Length baseline"), (axes[1], "sae_probe", "SAE probe")]:
    for is_h, c, lab in [(False, ORANGE, "System story"), (True, BLUE, "Human story")]:
        s = p[(p.Model == "Human") == is_h]
        ax.scatter(s[col], s.Engagement, s=22 if is_h else 14, color=c, alpha=0.9 if is_h else 0.6,
                   edgecolors="white", linewidths=0.6, label=lab, zorder=3 if is_h else 2)
    rho_all = spearman(p[col].to_numpy(), p.Engagement.to_numpy())
    sysm = p.Model != "Human"
    rho_sys = spearman(p[col][sysm].to_numpy(), p.Engagement[sysm].to_numpy())
    ax.set_title(f"{title}\nSpearman {rho_all:.2f} all, {rho_sys:.2f} system only", loc="left", color=INK)
    ax.set_xlabel("Predicted Engagement")
axes[0].set_ylabel("Mean human rating (1-5)")
axes[1].legend(frameon=False, loc="lower right", fontsize=8)
fig.tight_layout()
save(fig, "fig3_engagement_scatter")

# Figure 4: largest probe weights for Engagement.
f = pd.read_csv("results/hanna_engagement_features.csv").head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(4.8, 3.6))
cols = [BLUE if w > 0 else ORANGE for w in f.weight]
ax.barh(range(len(f)), f.weight, color=cols, height=0.62)
ax.set_yticks(range(len(f)), [f"#{i} ({pl})" for i, pl in zip(f.feature, f.pooling)])
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlabel("Probe weight (standardised feature)")
ax.set_title("SAE probe for Engagement: 15 largest weights\nblue raises the prediction, orange lowers it", loc="left", color=INK)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig4_top_features")
