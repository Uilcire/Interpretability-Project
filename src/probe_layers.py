"""Which layer of Gemma 2 2B, and which part of the story, best predicts HANNA ratings?

Reads data/features/hanna_layers_dense.npz (from notebooks/hanna_layers_colab.ipynb) and trains a
probe on the raw residual stream for every layer and pooling:

  mean         whole-story average (2,304 numbers)
  thirds       first, middle and last third side by side (6,912), so the probe can weigh them differently
  first_third, middle_third, last_third   one third alone
  last_token   the activation at the final token, the only position that has read the whole story

The probe is ridge regression (L2), not the Lasso used for the SAE probe. This is a screen of 130+
probes on dense activations, where the signal is spread over many correlated directions; ridge
handles that well and can be fitted for every strength at once, so the screen takes minutes, not
hours. The strength is chosen inside each training fold, and scores are 5-fold cross-validation over
all 96 prompts (grouped by prompt), the more stable evaluation for comparing many settings. The
15-prompt test set is not used here, so it stays clean for the final chosen setting.

Writes <out>/hanna_layers.csv and <out>/figures/fig5_layers.{png,pdf}.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import HANNA_CRITERIA, cluster_ci, load_hanna, ridge_all, spearman

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="data/features/hanna_layers_dense.npz")
ap.add_argument("--out", default="results")
ap.add_argument("--criteria", default="Engagement", help="comma-separated, or 'all'")
args = ap.parse_args()
CRITERIA = HANNA_CRITERIA if args.criteria == "all" else args.criteria.split(",")

d = load_hanna()
F = np.load(args.features)
pos = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"]).loc[d["Story ID"]].to_numpy()
TH = F["thirds"][pos]                       # [stories, layers, 3, hidden], float16
LAST = F["last"][pos]
W = F["third_tokens"][pos].astype(np.float64)
W /= W.sum(1, keepdims=True)
N_LAYERS = TH.shape[1]
groups = d.Prompt.to_numpy()


def features(layer, pooling):
    t = TH[:, layer].astype(np.float64)
    if pooling == "mean":
        return np.einsum("nkh,nk->nh", t, W)
    if pooling == "thirds":
        return t.reshape(len(t), -1)
    if pooling == "last_token":
        return LAST[:, layer].astype(np.float64)
    return t[:, ["first_third", "middle_third", "last_third"].index(pooling)]


POOLINGS = ["mean", "thirds", "first_third", "middle_third", "last_third", "last_token"]


def nested_cv(X, y):
    oof, edge = np.zeros(len(y)), 0
    for tr, te in GroupKFold(5).split(X, groups=groups):
        # Standardise with the outer training rows only; inner folds reuse that scaling, which
        # uses no information from the outer held-out prompts.
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        Xs = (X - mu) / sd
        K = Xs @ Xs.T
        pred_te, alphas = ridge_all(K, y, tr, te)
        inner = np.zeros((len(tr), len(alphas)))
        for itr, iva in GroupKFold(4).split(tr, groups=groups[tr]):
            inner[iva] = ridge_all(K, y, tr[itr], tr[iva], alphas)[0]
        s = np.array([spearman(inner[:, j], y[tr]) for j in range(len(alphas))])
        j = int(np.nanargmax(s))
        edge += j in (0, len(alphas) - 1)
        oof[te] = pred_te[:, j]
    return oof, edge


def run(layer, pooling, crit):
    y = d[crit].to_numpy()
    oof, edge = nested_cv(features(layer, pooling), y)
    out = []
    for view, idx in VIEWS.items():
        yy, pp = y[idx], oof[idx]
        ci = cluster_ci(groups[idx], lambda i: spearman(pp[i], yy[i]), n_boot=500)
        out.append(dict(criterion=crit, layer=layer, pooling=pooling, view=view, n=len(idx),
                        spearman=round(spearman(pp, yy), 3), ci_low=round(ci[0], 3),
                        ci_high=round(ci[1], 3), folds_at_grid_edge=edge))
    return out


VIEWS = {"all": np.arange(len(d)), "system": np.flatnonzero(~d.is_human.to_numpy()), "human": np.flatnonzero(d.is_human.to_numpy())}
jobs = [(L, p, c) for c in CRITERIA for L in range(N_LAYERS) for p in POOLINGS]
print(len(jobs), "probes")
# One at a time: each probe already uses every core through numpy's matrix routines, and running
# several together made them fight over the cores (about 2 seconds each this way).
res = []
for k, j in enumerate(jobs):
    res.append(run(*j))
    if (k + 1) % 20 == 0 or k + 1 == len(jobs):
        print(f"  {k + 1}/{len(jobs)} done", flush=True)
t = pd.DataFrame([r for rr in res for r in rr])
os.makedirs(f"{args.out}/figures", exist_ok=True)
t.to_csv(f"{args.out}/hanna_layers.csv", index=False)

for crit in CRITERIA:
    print(f"\n{crit}: cross-validated Spearman by layer")
    p = t[t.criterion == crit].pivot_table(index="layer", columns=["view", "pooling"], values="spearman")
    for view in ["all", "system", "human"]:
        print(f"\n[{view}]")
        print(p[view][POOLINGS].to_string())
    best = t[(t.criterion == crit)].sort_values("spearman", ascending=False).groupby("view").head(3)
    print("\nbest three per view:\n", best[["view", "layer", "pooling", "spearman", "ci_low", "ci_high"]].to_string(index=False))
print("\nprobes whose strength hit the edge of the grid in any fold:", int((t.folds_at_grid_edge > 0).sum() // 3))

# Figure: Engagement (or the first criterion) by layer, three poolings, three views.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300, "savefig.bbox": "tight",
})
crit = "Engagement" if "Engagement" in CRITERIA else CRITERIA[0]
SERIES = [("mean", "Whole-story mean", BLUE), ("thirds", "Thirds side by side", ORANGE), ("last_token", "Last token", AQUA)]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for ax, (view, title) in zip(axes, [("all", "All stories"), ("system", "System stories only"), ("human", "Human stories only")]):
    for pool, label, color in SERIES:
        r = t[(t.criterion == crit) & (t.pooling == pool) & (t["view"] == view)].sort_values("layer")
        ax.plot(r.layer, r.spearman, color=color, lw=2, label=label)
    ax.axvline(12, color=MUTED, lw=0.8, ls=":")
    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_xticks(range(0, N_LAYERS, 4))
axes[0].set_ylabel(f"{crit}, cross-validated Spearman")
axes[0].annotate("SAE layer", (12, axes[0].get_ylim()[0]), xytext=(3, 3), textcoords="offset points", fontsize=7.5, color=MUTED)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
for ext in ["png", "pdf"]:
    fig.savefig(f"{args.out}/figures/fig5_layers.{ext}")
print("wrote", f"{args.out}/hanna_layers.csv and {args.out}/figures/fig5_layers.png")
