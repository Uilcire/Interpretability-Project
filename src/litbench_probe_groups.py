"""How few features does the LitBench probe need, and what do they have in common?

    PYTHONPATH=src .venv/bin/python src/litbench_probe_groups.py

The probe of probe_litbench.py uses 13,152 SAE features. This script

1. ranks the features by the size of their weight in that probe (fitted on the training pairs) and refits the
   probe on the top N only, for several N. The test pairs are scored once per N.
2. takes the top N_GROUPED features and sorts them into groups: features whose weight favours the winner and
   features whose weight favours the loser are grouped separately, each by Ward's method on how the features
   vary together between stories that answer the same prompt (prompt mean and story length removed).
3. scores every story on every group (mean of the members' standardised activations) and reports, per group:
   the share of test pairs in which the winner has more of it, the accuracy of a probe on its members alone,
   and how much the top-N probe loses when the group is left out. It also fits a probe on the group scores alone.

4. checks what each group tracks in the text itself: the rank correlation, across training stories, of the
   group's score with simple statistics of the story's text (paragraph breaks, sentence length, quotation marks,
   first-person words, ...). This needs no description from outside and no judgement.

Writes results/litbench_families/: top_n.csv, probe_groups.csv, probe_group_members.csv, probe_groups.json,
probe_groups_text_check.csv and probe_group_scores.csv (one score per story and group).
"""
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from common import cluster_ci
from litbench_families import OUT, PROBE, boot_means, gram, member_matrix, within_prompt
from probe_litbench import CACHE, LAMS, SRC, design, fit_path, load_pairs, standardise
from scipy.stats import rankdata

NS = [10, 30, 100, 300, 1000, 3000]
N_GROUPED, K_GROUPS = 100, 10

words = lambda t: max(len(t.split()), 1)
paras = lambda t: [p for p in re.split(r"\n\s*\n", t) if p.strip()]
TEXT_STATS = {
    "paragraph breaks per 100 words": lambda t: 100 * len(re.findall(r"\n\s*\n", t)) / words(t),
    "single line breaks per 100 words": lambda t: 100 * len(re.findall(r"(?<!\n)\n(?!\n)", t)) / words(t),
    "words per paragraph": lambda t: np.mean([len(p.split()) for p in paras(t)] or [0]),
    "words per sentence": lambda t: words(t) / max(len(re.findall(r"[.!?]+", t)), 1),
    "quotation marks per 100 words": lambda t: 100 * (t.count('"') + t.count("\u201c") + t.count("\u201d")) / words(t),
    "said / asked / replied per 100 words": lambda t: 100 * len(re.findall(r"\b(?:said|asked|replied)\b", t)) / words(t),
    "I / me / my per 100 words": lambda t: 100 * len(re.findall(r"\b(?:I|me|my|myself|mine)\b", t)) / words(t),
    "lowercase i as a word per 100 words": lambda t: 100 * len(re.findall(r"(?<![\w'\u2019])i(?![\w])", t)) / words(t),
    "sentences starting in lowercase per 100": lambda t: 100 * len(re.findall(r"[.!?] +[a-z]", t)) / max(len(re.findall(r"[.!?]+", t)), 1),
    "ellipses per 100 words": lambda t: 100 * (t.count("...") + t.count("\u2026")) / words(t),
    "commas per 100 words": lambda t: 100 * t.count(",") / words(t),
    "thanks or edit note (yes / no)": lambda t: float(bool(re.search(r"(?i)\bedit\s*:|thanks? (?:you )?for|thank you", t))),
    "length in words (log)": lambda t: np.log(words(t)),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    P, S, info = load_pairs()
    tr, va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
    te = P[P.split == "test"]
    tc, trj, tgrp = te.c.to_numpy(), te.r.to_numpy(), te.group.to_numpy()
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    W = np.load(f"{PROBE}/weights_sae_mean.npz")
    w_full, keep = W["w"], W["keep"]
    A = design("mean", CACHE, keep)
    standardise(A, tr_rows)
    order = np.argsort(-np.abs(w_full))
    hit = lambda s: ((s[tc] - s[trj]) > 0).astype(float) + 0.5 * ((s[tc] - s[trj]) == 0)
    ci = lambda h: cluster_ci(tgrp, lambda i: float(h[i].mean()), n_boot=1000)

    def probe(X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        w, lam, _ = fit_path(X, tr, va, LAMS)
        return X @ w.astype(np.float32), w

    # ---- 1. the top N features only
    rows, h_top = [], {}
    for N in NS:
        s, _ = probe(A[:, order[:N]])
        h_top[N] = hit(s)
        lo, hi = ci(h_top[N])
        rows.append(dict(features=N, test_accuracy=float(h_top[N].mean()), ci_low=lo, ci_high=hi))
        print(f"top {N:5d} features: test {h_top[N].mean():.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    full = pd.read_csv(f"{PROBE}/scores.csv", usecols=["key", "sae_mean"]).sae_mean.to_numpy()
    lo, hi = ci(hit(full))
    rows.append(dict(features=len(keep), test_accuracy=float(hit(full).mean()), ci_low=lo, ci_high=hi))
    pd.DataFrame(rows).to_csv(f"{OUT}/top_n.csv", index=False)

    # ---- 2. group the top N_GROUPED features
    sel = order[:N_GROUPED]
    sign = np.sign(w_full[sel])
    grp = np.full(len(S), -1)
    grp[P.c.to_numpy()] = P.group.to_numpy()
    grp[P.r.to_numpy()] = P.group.to_numpy()
    loglen = np.log(np.load(f"{CACHE}/n_tokens.npy").astype(np.float64))
    At = A[tr_rows][:, sel].copy()
    within_prompt(At, grp[tr_rows], loglen[tr_rows])
    C = gram(At)
    lab, k0 = np.zeros(N_GROUPED, int), 0
    for sg in [1, -1]:
        idx = np.flatnonzero(sign == sg)
        k = max(1, int(round(K_GROUPS * len(idx) / N_GROUPED)))
        D = np.sqrt(np.clip(2 - 2 * C[np.ix_(idx, idx)], 0, None))
        np.fill_diagonal(D, 0)
        lab[idx] = fcluster(linkage(squareform(D, checks=False).astype(np.float64), method="ward"), k, "maxclust") - 1 + k0
        k0 += k
    K = k0

    # ---- 3. what each group is worth
    X = A[:, sel]
    G = np.ascontiguousarray(X @ member_matrix(lab))
    standardise(G, tr_rows)
    s_groups, w_groups = probe(G)
    c_all, r_all = P.c.to_numpy(), P.r.to_numpy()
    is_te, is_tr = (P.split == "test").to_numpy(), (P.split == "train").to_numpy()
    D = G[c_all] - G[r_all]
    more = ((D > 0) + 0.5 * (D == 0)).astype(float)
    lo, hi = boot_means(more[is_te], P.group.to_numpy()[is_te])
    base = h_top[N_GROUPED]
    desc = {}
    for p in [f"{OUT}/descriptions.json", f"{PROBE}/descriptions.json"]:
        if os.path.exists(p):
            desc.update(json.load(open(p)))
    g_rows = []
    for k in range(K):
        m = np.flatnonzero(lab == k)
        alone = hit(probe(X[:, m])[0])
        without = hit(probe(X[:, lab != k])[0])
        d = base - without
        dlo, dhi = ci(d)
        g_rows.append(dict(group=k, favours="winner" if sign[m[0]] > 0 else "loser", features=len(m),
                           winner_has_more_test=float(more[is_te, k].mean()), test_low=float(lo[k]), test_high=float(hi[k]),
                           winner_has_more_train=float(more[is_tr, k].mean()), accuracy_alone=float(alone.mean()),
                           loss_when_left_out=float(d.mean()), loss_low=dlo, loss_high=dhi, weight_in_group_probe=float(w_groups[k]),
                           members=" ".join(str(keep[sel[i]]) for i in m)))
    gdf = pd.DataFrame(g_rows)
    gdf.to_csv(f"{OUT}/probe_groups.csv", index=False)
    mem = pd.DataFrame(dict(rank=np.arange(1, N_GROUPED + 1), feature=keep[sel], weight=w_full[sel], group=lab,
                            description=[desc.get(str(f), {}).get("description", "").strip() for f in keep[sel]]))
    mem.to_csv(f"{OUT}/probe_group_members.csv", index=False)
    # ---- 4. what each group tracks in the text
    raw = pd.read_parquet("data/litbench/train.parquet", columns=["chosen_story", "rejected_story"])
    pk = pd.read_csv(f"{SRC}/pairs_keys.csv")
    d = raw.iloc[pk.row.to_numpy()]
    texts = pd.concat([d.chosen_story.set_axis(pk.chosen_key), d.rejected_story.set_axis(pk.rejected_key)])
    texts = texts[~texts.index.duplicated()].reindex(S.key.iloc[tr_rows])
    T = np.column_stack([texts.map(f).to_numpy(float) for f in TEXT_STATS.values()])
    rk = lambda M: (lambda R: (R - R.mean(0)) / R.std(0))(np.apply_along_axis(rankdata, 0, M))
    rho = rk(G[tr_rows]).T @ rk(T) / len(tr_rows)                     # groups x statistics, Spearman
    check = pd.DataFrame(rho, columns=list(TEXT_STATS)).round(3)
    check.insert(0, "group", range(K))
    check.to_csv(f"{OUT}/probe_groups_text_check.csv", index=False)
    pd.DataFrame(G, columns=[f"group_{k}" for k in range(K)]).assign(key=S.key.to_numpy()).to_csv(f"{OUT}/probe_group_scores.csv", index=False)
    print("\nwhat each group tracks (rank correlation with text statistics across training stories; three largest):")
    for k in range(K):
        top = np.argsort(-np.abs(rho[k]))[:3]
        print(f"  group {k}: " + " | ".join(f"{list(TEXT_STATS)[j]} {rho[k, j]:+.2f}" for j in top))

    hg = hit(s_groups)
    glo, ghi = ci(hg)
    res = {"top_n": rows, "grouped_features": N_GROUPED, "groups": K,
           "probe_on_group_scores": {"test_accuracy": float(hg.mean()), "ci95": [glo, ghi]},
           "probe_on_the_grouped_features": {"test_accuracy": float(base.mean())}}
    json.dump(res, open(f"{OUT}/probe_groups.json", "w"), indent=1)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(f"\n{K} groups of the top {N_GROUPED} features | probe on the {K} group scores: test {hg.mean():.3f} [{glo:.3f}, {ghi:.3f}] "
          f"| on the {N_GROUPED} features: {base.mean():.3f}")
    print(gdf.drop(columns=["members"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
