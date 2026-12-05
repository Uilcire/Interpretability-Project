"""Feature families built from the human-written LitBench stories.

    PYTHONPATH=src .venv/bin/python src/litbench_families.py

The ten families used so far came from HANNA, where most stories are machine-written. This script builds
families from LitBench's training stories instead, without looking at which story of a pair won.

1. Grouping. For every pair of SAE features it takes the correlation of their activations (log1p of the mean
   over the story) across the training stories, and merges features bottom-up (Ward's method) into K families.
   Two groupings are built:
     cofire          plain co-firing. Stories written for one prompt share a topic, so this partly groups by topic.
     within_prompt   before correlating, each feature has its prompt's mean removed, and then what story length
                     predicts. Features are then grouped by how they vary between stories answering the same
                     prompt, which is the comparison every LitBench pair makes.
2. Scores. A story's score on a family is the mean of its members' standardised activations.
3. Probe. The pairwise probe of probe_litbench.py on the K family scores alone, for several K, against
     random   families of the same sizes with members drawn at random (mean of N_RANDOM draws)
     pca      the K strongest directions of variation across the training stories
   and against the probe on all single features. Prompts never cross splits; the test pairs are scored once.
4. For K = 10 and 50 it writes each family's size, most central features and top stories, the share of pairs in
   which the winner has more of it, its weight in the K-family probe, and (K = 10) its level in each fifth of a story.

Writes results/litbench_families/: probe_by_size.csv, members.csv, families.csv, family_by_part.csv,
overlap_with_hanna_families.csv, results.json and log.txt.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import squareform

from common import SEED, cluster_ci, spearman
from probe_litbench import CACHE, LAMS, RES, acc, design, fit_path, load_pairs, standardise

OUT, PROBE = f"{RES}/litbench_families", f"{RES}/litbench_probe"
KS = [5, 10, 25, 50, 100, 200, 400, 800, 1600]
NAMED = [("cofire", 10), ("within_prompt", 10), ("cofire", 50), ("within_prompt", 50)]
N_RANDOM, N_CENTRAL, N_STORIES = 3, 15, 6


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def gram(At):
    """Correlation between every two columns of At (columns already have mean 0 and SD 1)."""
    return (At.T @ At) / np.float32(len(At))


def tree(C):
    """Ward tree over features, from their correlation matrix."""
    D = np.sqrt(np.clip(2 - 2 * C, 0, None))
    np.fill_diagonal(D, 0)
    return linkage(squareform(D, checks=False).astype(np.float64), method="ward")


def within_prompt(At, g, loglen, block=4096):
    """In place: each column minus its prompt's mean, then minus what story length predicts, then SD 1 again."""
    _, inv = np.unique(g, return_inverse=True)
    n = len(g)
    Mg = sparse.csr_matrix(((1.0 / np.bincount(inv)[inv]).astype(np.float32), (inv, np.arange(n))), shape=(inv.max() + 1, n))
    means = Mg @ At
    L = np.column_stack([loglen, loglen ** 2]).astype(np.float64)
    L = L - (Mg.astype(np.float64) @ L)[inv]
    L /= L.std(0)
    for i in range(0, n, block):
        At[i:i + block] -= means[inv[i:i + block]]
    del means
    beta = np.linalg.solve(L.T @ L, (L.T.astype(np.float32) @ At).astype(np.float64)).astype(np.float32)
    ss = np.zeros(At.shape[1])
    for i in range(0, n, block):
        At[i:i + block] -= L[i:i + block].astype(np.float32) @ beta
        ss += (At[i:i + block].astype(np.float64) ** 2).sum(0)
    sd = np.sqrt(ss / n)
    sd[sd < 1e-6] = 1.0
    for i in range(0, n, block):
        At[i:i + block] /= sd.astype(np.float32)


def member_matrix(lab):
    """features x families: 1 / family size where the feature belongs to the family."""
    M = np.zeros((len(lab), lab.max() + 1), np.float32)
    M[np.arange(len(lab)), lab] = 1
    return M / M.sum(0)


def boot_means(V, groups, n_boot=1000, seed=SEED):
    """95% interval for each column mean of V (rows = pairs), resampling whole prompts."""
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    sums, cnt = np.zeros((G, V.shape[1])), np.bincount(inv, minlength=G).astype(float)
    np.add.at(sums, inv, V)
    rng, out = np.random.default_rng(seed), np.empty((n_boot, V.shape[1]))
    for b in range(n_boot):
        k = np.bincount(rng.integers(0, G, G), minlength=G)
        out[b] = (k @ sums) / (k @ cnt)
    return np.percentile(out, 2.5, 0), np.percentile(out, 97.5, 0)


def main():
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log.txt", "w").close()
    t0 = time.time()
    P, S, info = load_pairs()
    tr, va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
    te = P[P.split == "test"]
    tc, trj, tgrp = te.c.to_numpy(), te.r.to_numpy(), te.group.to_numpy()
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    N = len(S)
    grp = np.full(N, -1)
    grp[P.c.to_numpy()] = P.group.to_numpy()
    grp[P.r.to_numpy()] = P.group.to_numpy()
    loglen = np.log(np.load(f"{CACHE}/n_tokens.npy").astype(np.float64))
    W = np.load(f"{PROBE}/weights_sae_mean.npz")
    keep = W["keep"]
    A = design("mean", CACHE, keep)
    standardise(A, tr_rows)
    say(f"{len(keep)} features, {len(tr_rows)} training stories, {len(P)} pairs | inputs ready {time.time() - t0:.0f}s")

    # ---- the two groupings, from training stories only
    At = A[tr_rows]
    C = gram(At)
    trees = {"cofire": tree(C)}
    say(f"cofire tree built {time.time() - t0:.0f}s")
    evals, V = eigh(C, subset_by_index=[len(keep) - max(KS), len(keep) - 1])
    V = V[:, ::-1].astype(np.float32)                      # strongest direction first
    say(f"share of variance in the first 10 / 100 / {max(KS)} directions: "
        f"{evals[::-1][:10].sum() / len(keep):.3f} / {evals[::-1][:100].sum() / len(keep):.3f} / {evals.sum() / len(keep):.3f}")
    within_prompt(At, grp[tr_rows], loglen[tr_rows])
    Cw = gram(At)
    del At
    trees["within_prompt"] = tree(Cw)
    Cs = {"cofire": C, "within_prompt": Cw}
    say(f"within_prompt tree built {time.time() - t0:.0f}s")

    # ---- probes on family scores
    def probe(X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        standardise(X, tr_rows)
        w, lam, _ = fit_path(X, tr, va, LAMS)
        return X @ w.astype(np.float32), w, lam

    hit = lambda s: ((s[tc] - s[trj]) > 0).astype(float) + 0.5 * ((s[tc] - s[trj]) == 0)
    single = pd.read_csv(f"{PROBE}/scores.csv", usecols=["key", "sae_mean"])
    assert single.key.tolist() == S.key.tolist()
    h_single = hit(single.sae_mean.to_numpy())
    rng, rows, fam_scores = np.random.default_rng(SEED), [], {}
    for K in KS:
        hits = {}
        for grouping, L in trees.items():
            lab = fcluster(L, K, "maxclust") - 1
            s, w, lam = probe(A @ member_matrix(lab))
            hits[grouping] = hit(s)
            fam_scores[grouping, K] = (lab, s, w, lam)
        base = fcluster(trees["cofire"], K, "maxclust") - 1
        rand = [hit(probe(A @ member_matrix(rng.permutation(base)))[0]) for _ in range(N_RANDOM)]
        hits["pca"] = hit(probe(A @ V[:, :K])[0])
        r_mean = np.mean(rand, 0)
        for model in ["cofire", "within_prompt", "pca"]:
            h = hits[model]
            row = dict(model=model, K=K, test_accuracy=float(h.mean()))
            row["ci_low"], row["ci_high"] = cluster_ci(tgrp, lambda i: float(h[i].mean()), n_boot=1000)
            d = h - r_mean
            row["gain_over_random"] = float(d.mean())
            row["gain_low"], row["gain_high"] = cluster_ci(tgrp, lambda i: float(d[i].mean()), n_boot=1000)
            d = h - h_single
            row["minus_all_single_features"] = float(d.mean())
            rows.append(row)
        rows.append(dict(model="random", K=K, test_accuracy=float(r_mean.mean())))
        say(f"K {K:5d} | cofire {hits['cofire'].mean():.3f} | within_prompt {hits['within_prompt'].mean():.3f} | random {r_mean.mean():.3f} "
            f"| pca {hits['pca'].mean():.3f} | all single features {h_single.mean():.3f} | {time.time() - t0:.0f}s")
        pd.DataFrame(rows).to_csv(f"{OUT}/probe_by_size.csv", index=False)
    del V

    # ---- the named sets
    fire = (np.load(f"{CACHE}/whole_max.npy", mmap_mode="r")[np.sort(tr_rows)[::4]][:, keep] > 0).mean(0)
    members = pd.DataFrame(dict(feature=keep, fires_in=fire.round(3)))
    keys = S.key.to_numpy()
    c_all, r_all, g_all = P.c.to_numpy(), P.r.to_numpy(), P.group.to_numpy()
    is_te, is_tr = (P.split == "test").to_numpy(), (P.split == "train").to_numpy()
    fam_rows, res = [], {"pairs": info}
    for grouping, K in NAMED:
        lab, s, w, lam = fam_scores[grouping, K]
        M = member_matrix(lab)
        Sc = A @ M
        standardise(Sc, tr_rows)
        CM = Cs[grouping] @ M                                   # mean correlation of every feature with each family's members
        central = CM[np.arange(len(lab)), lab] / np.sqrt(np.einsum("fk,fk->k", M, CM))[lab]   # correlation with its own family's score
        members[f"{grouping}_K{K}"], members[f"{grouping}_K{K}_centrality"] = lab, central.round(3)
        D = Sc[c_all] - Sc[r_all]
        more = ((D > 0) + 0.5 * (D == 0)).astype(float)
        lo, hi = boot_means(more[is_te], g_all[is_te])
        for k in range(K):
            m = np.flatnonzero(lab == k)
            top = tr_rows[np.argsort(-Sc[tr_rows, k])[:N_STORIES]]
            fam_rows.append(dict(
                grouping=grouping, K=K, family=k, features=len(m),
                winner_has_more_train=round(float(more[is_tr, k].mean()), 4), winner_has_more_test=round(float(more[is_te, k].mean()), 4),
                test_low=round(float(lo[k]), 4), test_high=round(float(hi[k]), 4), probe_weight=round(float(w[k]), 4),
                rho_log_tokens=round(spearman(Sc[tr_rows, k], loglen[tr_rows]), 3),
                central_features=" ".join(str(keep[i]) for i in m[np.argsort(-central[m])[:N_CENTRAL]]),
                top_stories=" ".join(keys[top])))
        res[f"{grouping}_K{K}"] = {"test_accuracy": float(hit(s).mean()), "lam": lam}
    members.to_csv(f"{OUT}/members.csv", index=False)
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(f"{OUT}/families.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 50)
    for grouping in ["cofire", "within_prompt"]:
        say(f"\nFamilies at K = 10, grouping = {grouping}\n" +
            fam[(fam.K == 10) & (fam.grouping == grouping)].drop(columns=["grouping", "K", "central_features", "top_stories"]).to_string(index=False))

    # ---- how the new families relate to the ten HANNA families
    old = pd.read_csv(f"{RES}/feature_families/members.csv", usecols=["feature", "cofire_K10"]).rename(columns={"cofire_K10": "hanna_family"})
    both = members.merge(old, on="feature")
    for grouping in ["cofire", "within_prompt"]:
        ct = pd.crosstab(both[f"{grouping}_K10"], both.hanna_family)
        ct.to_csv(f"{OUT}/overlap_with_hanna_families_{grouping}.csv")
        say(f"\nfeatures shared with the HANNA grouping: {len(both)} | rows = new {grouping} family, columns = HANNA family\n" + ct.to_string())

    # ---- level of each K = 10 family in each fifth of a story
    del A
    sm = np.load(f"{CACHE}/slice_mean.npy", mmap_mode="r")
    Mb = np.hstack([member_matrix(fam_scores[g, 10][0]) for g in ["cofire", "within_prompt"]])       # features x 20
    s1, s2, n_parts = np.zeros(len(keep)), np.zeros(len(keep)), sm.shape[1]
    srt = np.sort(tr_rows)
    for i in range(0, len(srt), 512):
        x = sm[srt[i:i + 512]][:, :, keep].astype(np.float64)
        s1 += x.sum((0, 1))
        s2 += (x * x).sum((0, 1))
    n = len(srt) * n_parts
    mu = (s1 / n).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 1e-12)).astype(np.float32)
    F = np.empty((N, n_parts, Mb.shape[1]), np.float32)
    for i in range(0, N, 512):
        F[i:i + 512] = ((sm[i:i + 512][:, :, keep].astype(np.float32) - mu) / sd) @ Mb
    F = (F - F[tr_rows].mean((0, 1))) / F[tr_rows].std((0, 1))
    prof = F[tr_rows].mean(0)
    D = (F[c_all] - F[r_all]).reshape(len(P), -1)
    lo, hi = boot_means(D, g_all)
    part_rows = []
    for gi, grouping in enumerate(["cofire", "within_prompt"]):
        for p in range(n_parts):
            for k in range(10):
                j = p * 20 + gi * 10 + k
                part_rows.append(dict(grouping=grouping, family=k, part=p + 1, average_level_sd=float(prof[p, gi * 10 + k]),
                                      winner_minus_loser_sd=float(D[:, j].mean()), lo=float(lo[j]), hi=float(hi[j])))
    pd.DataFrame(part_rows).to_csv(f"{OUT}/family_by_part.csv", index=False)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
    say(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
