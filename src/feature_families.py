"""Group SAE features that fire in the same stories into families, and test a probe on the families.

A single SAE feature is narrow ("the word job", "monsters and zombies"). Features that tend to fire
in the same stories may together describe something broader. This script:

  1. Groups features by co-firing. For every pair of features it takes the correlation, across
     training stories, of their log1p mean-pooled activations, and merges features bottom-up
     (Ward's method) into K families. Features that fire in under 5% of training stories are left out.
     Two groupings are built:
       family     plain co-firing. HANNA's ten systems each write in their own way, so this
                  grouping partly rediscovers which system wrote a story.
       family_ws  co-firing within source: before correlating, the part of each feature that
                  source and length predict is removed, so features are grouped by what they share
                  among stories of the same source and similar length.
  2. Scores each story on each family: the average of the members' standardised activations, once
     from mean-pooled and once from max-pooled values, so K families give 2K numbers per story.
  3. Tests a ridge probe on those 2K numbers for Engagement, by 5-fold cross-validation over all
     96 prompts. The families are rebuilt inside each fold from its training stories only.

Comparisons, on the same folds:
  single   ridge on all single features (the probe from probe_control.py)
  random   the same family sizes with members drawn at random (mean of N_RANDOM draws): shows
           whether co-firing matters or any averaging would do
  pca      the 2K strongest directions of variation across stories: a compression that is free to
           mix all features, so it is harder to read but shows how few numbers the signal needs

Targets: Engagement, and the "leftover" (Engagement minus what source and length predict, as in
probe_control.py). The test split is not used. Intervals resample prompts.

It then builds one fixed set of families from the training split, for naming: per family its size,
how it relates to Engagement, length and source, its most central members and its top stories.

Writes results/feature_families/probe_by_size.csv, families.csv and members.csv, and the figure
results/figures/fig6_families (PNG and PDF).
In families.csv and members.csv, `grouping` is "cofire" (family) or "within_source" (family_ws).
Run from the project root:  PYTHONPATH=src .venv/bin/python src/feature_families.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import GroupKFold

from common import SEED, cluster_ci, load_hanna, ridge_all, spearman

CRIT, MIN_ACTIVE = "Engagement", 0.05
KS = [5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200]
NAMED_KS = [10, 50]            # family sizes written out for naming
N_RANDOM, N_CENTRAL, N_STORIES = 5, 15, 6
OUT = "results/feature_families"
os.makedirs(OUT, exist_ok=True)

d = load_hanna()
F = np.load("data/features/hanna_L12_16k.npz")
pos = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"]).loc[d["Story ID"]].to_numpy()
MEAN, MAX = np.log1p(F["mean"][pos]).astype(np.float64), np.log1p(F["max"][pos]).astype(np.float64)
y, groups, human = d[CRIT].to_numpy(), d.Prompt.to_numpy(), d.is_human.to_numpy()
lw = d.log_words.to_numpy()
Z = np.column_stack([pd.get_dummies(d.Model).to_numpy(float), lw - lw.mean(), (lw - lw.mean()) ** 2])


def baseline(fit_rows):
    """Source + length prediction for every story, fitted on `fit_rows` only."""
    return Z @ np.linalg.lstsq(Z[fit_rows], y[fit_rows], rcond=None)[0]


def ridge(K, target_of, tr, te):
    """Ridge predictions for `te`, strength chosen by inner 4-fold CV grouped by prompt (as in probe_control.py)."""
    pred, alphas = ridge_all(K, target_of(tr), tr, te)
    inner, truth = np.zeros((len(tr), len(alphas))), np.zeros(len(tr))
    for itr, iva in GroupKFold(4).split(tr, groups=groups[tr]):
        t = target_of(tr[itr])
        inner[iva], truth[iva] = ridge_all(K, t, tr[itr], tr[iva], alphas)[0], t[tr[iva]]
    j = int(np.nanargmax([spearman(inner[:, k], truth) for k in range(len(alphas))]))
    return pred[:, j]


def z(A, tr):
    return (A - A[tr].mean(0)) / A[tr].std(0)


def tree(A, tr):
    """Ward tree over features, from their correlations across the training stories."""
    C = A[tr].T @ A[tr] / len(tr)
    return linkage(squareform(np.sqrt(np.clip(2 - 2 * C, 0, None)), checks=False), method="ward")


def within_source(A, tr):
    """Each column minus what source and length predict (fitted on the training rows), standardised again."""
    return z(A - Z @ np.linalg.lstsq(Z[tr], A[tr], rcond=None)[0], tr)


def scores(A, lab, tr):
    """One column per family: the mean of its members' standardised columns, standardised again."""
    onehot = np.zeros((A.shape[1], lab.max() + 1))
    onehot[np.arange(A.shape[1]), lab] = 1
    return z(A @ (onehot / onehot.sum(0)), tr)


TARGETS = {"Engagement": lambda rows: y, "leftover": lambda rows: y - baseline(rows)}


def figure(res):
    """Cross-validated Spearman against how many numbers describe a story, all stories."""
    blue, orange, gray, ink, muted, grid = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e0"
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": grid, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    lines = [("family", "Families (co-firing)", blue, "o"), ("pca", "PCA directions", orange, "s"), ("random", "Random groups", gray, "^")]
    titles = {"Engagement": "Engagement", "leftover": "Leftover after source and length"}
    for ax, tname in zip(axes, TARGETS):
        r = res[(res.target == tname) & (res.view == "all")]
        single = r[r.model == "single"].spearman.iloc[0]
        ax.axhline(single, color=ink, linestyle="--", linewidth=1)
        ax.text(0.98, single, "all single features", color=ink, ha="right", va="bottom", fontsize=8, transform=ax.get_yaxis_transform())
        for model, label, color, marker in lines:
            q = r[r.model == model]
            ax.plot(q.numbers_per_story, q.spearman, color=color, marker=marker, markersize=3.5, linewidth=1.4, label=label)
            if model == "family":
                ax.fill_between(q.numbers_per_story, q.ci_low, q.ci_high, color=color, alpha=0.12, linewidth=0)
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_title(titles[tname], loc="left")
        ax.set_xlabel("Numbers per story (2 per family)")
    axes[0].set_ylabel("Spearman, cross-validated")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    os.makedirs("results/figures", exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(f"results/figures/fig6_families.{ext}")
    plt.close(fig)
    print("wrote results/figures/fig6_families.png")


def main():
    # ---- cross-validated probes at every family count
    P, base = {}, np.zeros(len(y))
    rng = np.random.default_rng(SEED)
    for f, (tr, te) in enumerate(GroupKFold(5).split(y, groups=groups)):
        keep = (MEAN[tr] > 0).mean(0) >= MIN_ACTIVE
        A, B = z(MEAN[:, keep], tr), z(MAX[:, keep], tr)
        both = np.hstack([A, B])
        L, Lws = tree(A, tr), tree(within_source(A, tr), tr)
        _, s, Vt = np.linalg.svd(both[tr] - both[tr].mean(0), full_matrices=False)
        inputs = {("single", 0, 0): both}
        for K in KS:
            lab, labws = fcluster(L, K, "maxclust") - 1, fcluster(Lws, K, "maxclust") - 1
            inputs[("family", K, 0)] = np.hstack([scores(A, lab, tr), scores(B, lab, tr)])
            inputs[("family_ws", K, 0)] = np.hstack([scores(A, labws, tr), scores(B, labws, tr)])
            for r in range(N_RANDOM):
                shuffled = rng.permutation(lab)
                inputs[("random", K, r)] = np.hstack([scores(A, shuffled, tr), scores(B, shuffled, tr)])
            if 2 * K <= len(s):
                inputs[("pca", K, 0)] = z((both - both[tr].mean(0)) @ Vt[:2 * K].T, tr)
        for key, X in inputs.items():
            G = X @ X.T
            for tname, target in TARGETS.items():
                P.setdefault(key + (tname,), np.zeros(len(y)))[te] = ridge(G, target, tr, te)
        base[te] = baseline(tr)[te]
        print(f"cv fold {f + 1}/5 done", flush=True)

    truth = {"Engagement": y, "leftover": y - base}
    views = {"all": np.ones(len(y), bool), "system": ~human, "human": human}
    rows = []
    for kind, K in sorted({k[:2] for k in P}, key=lambda k: (["single", "family", "family_ws", "random", "pca"].index(k[0]), k[1])):
        for tname, t in truth.items():
            preds = [P[k] for k in P if k[:2] == (kind, K) and k[3] == tname]
            rand = [P[k] for k in P if k[:2] == ("random", K) and k[3] == tname]
            for view, mask in views.items():
                idx = np.flatnonzero(mask)
                stat = lambda i, ps=preds: float(np.mean([spearman(p[i], t[i]) for p in ps]))
                ci = cluster_ci(groups[idx], lambda i: stat(idx[i]), n_boot=1000)
                row = dict(model=kind, families=K, numbers_per_story=(both.shape[1] if kind == "single" else 2 * K),
                           target=tname, view=view, spearman=round(stat(idx), 3), ci_low=round(ci[0], 3), ci_high=round(ci[1], 3))
                if kind.startswith("family"):   # paired gain over random groups of the same sizes
                    gain = lambda i: stat(i) - float(np.mean([spearman(p[i], t[i]) for p in rand]))
                    gci = cluster_ci(groups[idx], lambda i: gain(idx[i]), n_boot=1000)
                    row.update(gain_over_random=round(gain(idx), 3), gain_low=round(gci[0], 3), gain_high=round(gci[1], 3))
                rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT}/probe_by_size.csv", index=False)
    figure(res)
    wide = res[res.target == "Engagement"].pivot_table(index=["model", "families"], columns="view", values="spearman", sort=False)
    print("\nEngagement, cross-validated Spearman\n", wide[["all", "system", "human"]].to_string())
    wide = res[res.target == "leftover"].pivot_table(index=["model", "families"], columns="view", values="spearman", sort=False)
    print("\nLeftover after source and length, cross-validated Spearman\n", wide[["all", "system", "human"]].to_string())
    for tname in TARGETS:
        print(f"\nGain of families over random groups ({tname}, all stories)")
        print(res[res.model.str.startswith("family") & (res.target == tname) & (res.view == "all")][["model", "families", "spearman", "gain_over_random", "gain_low", "gain_high"]].to_string(index=False))

    # ---- one fixed set of families per grouping, from the training split, for naming
    tr = np.flatnonzero((d.split == "train").to_numpy())
    keep = np.flatnonzero((MEAN[tr] > 0).mean(0) >= MIN_ACTIVE)
    A = z(MEAN[:, keep], tr)
    left = y - baseline(tr)
    sysm = ~human[tr]
    members = pd.DataFrame(dict(feature=keep, fires_in=(MEAN[tr][:, keep] > 0).mean(0).round(3)))
    fam_rows = []
    for grouping, basis in [("cofire", A), ("within_source", within_source(A, tr))]:
        L = tree(basis, tr)
        for K in NAMED_KS:
            lab = fcluster(L, K, "maxclust") - 1
            S = scores(A, lab, tr)                      # story scores from the plain activations
            central = (basis[tr] * scores(basis, lab, tr)[tr][:, lab]).mean(0)   # each feature's correlation with its own family
            members[f"{grouping}_K{K}"], members[f"{grouping}_K{K}_centrality"] = lab, central.round(3)
            for k in range(K):
                m, s = np.flatnonzero(lab == k), S[tr, k]
                top = tr[np.argsort(-s)[:N_STORIES]]
                src = d.Model.iloc[tr[np.argsort(-s)[:40]]].value_counts()
                lci = cluster_ci(groups[tr], lambda i: spearman(s[i], left[tr][i]), n_boot=1000)
                fam_rows.append(dict(
                    grouping=grouping, K=K, family=k, features=len(m),
                    rho_engagement=round(spearman(s, y[tr]), 3), rho_engagement_system=round(spearman(s[sysm], y[tr][sysm]), 3),
                    rho_leftover=round(spearman(s, left[tr]), 3), rho_leftover_low=round(lci[0], 3), rho_leftover_high=round(lci[1], 3),
                    rho_log_words=round(spearman(s, lw[tr]), 3),
                    human_minus_system_sd=round(float(s[~sysm].mean() - s[sysm].mean()), 2),
                    top40_sources=", ".join(f"{a} {b}" for a, b in src.head(3).items()),
                    central_features=" ".join(str(keep[i]) for i in m[np.argsort(-central[m])[:N_CENTRAL]]),
                    top_stories="; ".join(f"{d['Story ID'].iloc[i]} {d.Model.iloc[i]} E={y[i]:.1f}" for i in top)))
    members.to_csv(f"{OUT}/members.csv", index=False)
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(f"{OUT}/families.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    for grouping in ["cofire", "within_source"]:
        print(f"\nFamilies at K=10, grouping = {grouping} (training split)")
        print(fam[(fam.K == 10) & (fam.grouping == grouping)].drop(columns=["grouping", "K", "central_features", "top_stories"]).to_string(index=False))


if __name__ == "__main__":
    main()
