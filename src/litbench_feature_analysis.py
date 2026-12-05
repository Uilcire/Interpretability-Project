"""What the LitBench probe relies on: a closer look at its strongest features and the ten sets.

    PYTHONPATH=src .venv/bin/python src/litbench_feature_analysis.py

  1. Strengths or flaws? The probe's score is split into the part from features with a positive weight (the winner
     tends to have more of them) and the part from features with a negative weight. Each part is scored alone.
  2. Is it only catching badly written stories? Test pairs are sorted by how unpolished the less polished of the
     two stories is (sets "Unpolished writing" and "Non-standard English"), and by how much the two stories differ
     in it. The probe's accuracy is reported in each third.
  3. Where in a story does each set matter? The share of test pairs in which the winner has more of a set, within
     each fifth of the story.
  4. Does a set matter more when readers were more decisive? The same share by quartile of the upvote ratio.
  5. One table for the 40 strongest features: weight, the share of test pairs in which the winner has more of it
     with and without line breaks, how often it fires, and the fifth in which it separates winners best.

Writes results/litbench_features/: analysis.json, sets_by_part.csv, sets_by_upvote_gap.csv and top_features.csv.
"""
import json
import os

import numpy as np
import pandas as pd

from common import cluster_ci
from litbench_families import boot_means
from probe_litbench import CACHE, DATA, RES, design, load_pairs, standardise

OUT, FAM, PROBE = f"{RES}/litbench_features", f"{RES}/litbench_families", f"{RES}/litbench_probe"
FCACHE = f"{DATA}/cache/litbench_flat"


def main():
    os.makedirs(OUT, exist_ok=True)
    P, S, _ = load_pairs()
    te = P[P.split == "test"]
    tc, trj, tgrp = te.c.to_numpy(), te.r.to_numpy(), te.group.to_numpy()
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    hit = lambda s: ((s[tc] - s[trj]) > 0).astype(float) + 0.5 * ((s[tc] - s[trj]) == 0)
    stat = lambda h, g=tgrp: {"accuracy": float(h.mean()), "ci95": list(cluster_ci(g, lambda i: float(h[i].mean()), n_boot=1000)), "pairs": int(len(h))}
    W = np.load(f"{PROBE}/weights_sae_mean.npz")
    w, keep = W["w"].astype(np.float32), W["keep"]
    A = design("mean", CACHE, keep)
    standardise(A, tr_rows)
    res = {}

    # ---- 1. strengths or flaws
    s_all, s_pos, s_neg = A @ w, A[:, w > 0] @ w[w > 0], A[:, w < 0] @ w[w < 0]
    res["score_parts"] = {
        "all features": stat(hit(s_all)),
        "only features with a positive weight": {**stat(hit(s_pos)), "features": int((w > 0).sum())},
        "only features with a negative weight": {**stat(hit(s_neg)), "features": int((w < 0).sum())},
        "sd_of_positive_part_over_training_stories": float(s_pos[tr_rows].std()), "sd_of_negative_part": float(s_neg[tr_rows].std()),
        "correlation_of_the_two_parts": float(np.corrcoef(s_pos[tr_rows], s_neg[tr_rows])[0, 1]),
    }
    d = hit(s_neg) - hit(s_pos)
    res["score_parts"]["negative minus positive"] = {"gain": float(d.mean()), "ci95": list(cluster_ci(tgrp, lambda i: float(d[i].mean()), n_boot=1000))}
    print(json.dumps(res["score_parts"], indent=1), flush=True)

    # ---- 2. only catching badly written stories?
    G = pd.read_csv(f"{FAM}/probe_group_scores.csv")
    assert G.key.tolist() == S.key.tolist()
    names = {int(k): v["short"] for k, v in json.load(open(f"{FAM}/probe_group_names.json")).items() if k.isdigit()}
    rough = (G.group_9.to_numpy() + G.group_8.to_numpy()) / 2             # unpolished writing + non-standard English
    h = hit(s_all)
    worse, gap = np.maximum(rough[tc], rough[trj]), np.abs(rough[tc] - rough[trj])
    res["by_polish"] = {}
    for label, v in [("how unpolished the less polished story is", worse), ("how much the two stories differ in polish", gap)]:
        cuts = np.quantile(v, [1 / 3, 2 / 3])
        third = np.digitize(v, cuts)
        res["by_polish"][label] = {["lowest third", "middle third", "highest third"][t]: stat(h[third == t], tgrp[third == t]) for t in range(3)}
    wrong_side = (rough[tc] > rough[trj])                                  # the winner is the less polished story
    res["by_polish"]["pairs where the winner is the less polished story"] = {
        "share_of_test_pairs": float(wrong_side.mean()), "probe_accuracy_there": float(h[wrong_side].mean()),
        "probe_accuracy_elsewhere": float(h[~wrong_side].mean())}
    print(json.dumps(res["by_polish"], indent=1), flush=True)

    # ---- 3. each set within each fifth of the story
    mem = pd.read_csv(f"{FAM}/probe_group_members.csv")
    feats, lab, K = mem.feature.to_numpy(), mem.group.to_numpy(), mem.group.max() + 1
    M = np.zeros((len(feats), K), np.float32)
    M[np.arange(len(feats)), lab] = 1
    M /= M.sum(0)
    sm = np.load(f"{CACHE}/slice_mean.npy", mmap_mode="r")
    N, n_parts = sm.shape[0], sm.shape[1]
    X5 = np.empty((N, n_parts, len(feats)), np.float32)
    for i in range(0, N, 1024):
        X5[i:i + 1024] = sm[i:i + 1024][:, :, feats]
    mu, sd = X5[tr_rows].mean((0, 1)), X5[tr_rows].std((0, 1))
    F5 = ((X5 - mu) / sd) @ M                                              # stories x fifths x sets
    D = (F5[tc] - F5[trj]).reshape(len(tc), -1)
    more = ((D > 0) + 0.5 * (D == 0)).astype(float)
    lo, hi = boot_means(more, tgrp)
    rows = [dict(group=k, name=names[k], part=p + 1, winner_has_more=float(more[:, p * K + k].mean()), low=float(lo[p * K + k]), high=float(hi[p * K + k]),
                 average_level_sd=float(((F5[tr_rows, p, k]).mean() - F5[tr_rows][:, :, k].mean()) / F5[tr_rows][:, :, k].std()))
            for k in range(K) for p in range(n_parts)]
    by_part = pd.DataFrame(rows)
    by_part.to_csv(f"{OUT}/sets_by_part.csv", index=False)
    print("share of test pairs where the winner has more, by fifth of the story:")
    print((100 * by_part.pivot(index="name", columns="part", values="winner_has_more")).round(1).to_string(), flush=True)
    print("average level by fifth (SD):")
    print(by_part.pivot(index="name", columns="part", values="average_level_sd").round(2).to_string(), flush=True)

    # ---- 4. each set by how decisive the readers were
    raw = pd.read_parquet("data/litbench/train.parquet", columns=["chosen_upvotes", "rejected_upvotes"]).iloc[te.row.to_numpy()]
    ratio = (raw.chosen_upvotes.to_numpy() / np.maximum(raw.rejected_upvotes.to_numpy(), 1)).astype(float)
    q = np.digitize(ratio, np.quantile(ratio, [0.25, 0.5, 0.75]))
    Gm = G[[f"group_{k}" for k in range(K)]].to_numpy()
    Dw = Gm[tc] - Gm[trj]
    mw = ((Dw > 0) + 0.5 * (Dw == 0)).astype(float)
    rows = [dict(group=k, name=names[k], **{f"quarter_{t + 1}": float(mw[q == t, k].mean()) for t in range(4)}) for k in range(K)]
    rows.append(dict(group=-1, name="full probe accuracy", **{f"quarter_{t + 1}": float(h[q == t].mean()) for t in range(4)}))
    gapdf = pd.DataFrame(rows)
    gapdf.to_csv(f"{OUT}/sets_by_upvote_gap.csv", index=False)
    res["upvote_ratio_cuts"] = np.quantile(ratio, [0.25, 0.5, 0.75]).tolist()
    print("by quarter of the upvote ratio (cuts", [round(x, 2) for x in res["upvote_ratio_cuts"]], "):")
    print((100 * gapdf.set_index("name").drop(columns="group")).round(1).to_string(), flush=True)

    # ---- 5. the strongest features, one row each
    order = np.argsort(-np.abs(w))[:40]
    fa = pd.read_csv(f"{PROBE}/features_all.csv").set_index("feature")
    bp = pd.read_csv(f"{RES}/litbench_structure/features_by_part.csv").set_index("feature")
    shift = pd.read_csv(f"{RES}/litbench_flat/feature_shift.csv").set_index("feature")
    at = {k: i for i, k in enumerate(open(f"{FCACHE}/keys.txt").read().split())}
    fc, fr = te.chosen_key.map(at).to_numpy(), te.rejected_key.map(at).to_numpy()
    fm = np.load(f"{FCACHE}/whole_mean.npy", mmap_mode="r")
    ids = keep[order]
    Fl = np.asarray(fm[:, ids], np.float32)
    dfl = Fl[fc] - Fl[fr]
    flat_share = ((dfl > 0).sum(0) / np.maximum((dfl != 0).sum(0), 1))
    flat_rank = shift.weight_flat.abs().rank(ascending=False)
    grp = mem.set_index("feature").group
    top = pd.DataFrame(dict(
        rank=np.arange(1, 41), feature=ids, weight=w[order], set=[names.get(int(grp.get(f, -1)), "") for f in ids],
        fires_in=fa.fires_in.reindex(ids).to_numpy(), fires_in_flat=shift.fires_in_flat.reindex(ids).to_numpy(),
        winner_has_more_test=fa.winner_has_more_test.reindex(ids).to_numpy(), winner_has_more_test_flat=flat_share,
        rank_in_flat_probe=flat_rank.reindex(ids).to_numpy(),
        strongest_fifth=[int(np.argmax(np.abs(bp.loc[f, [f"test_part{p}" for p in range(1, 6)]].to_numpy(float) - 0.5))) + 1 for f in ids]))
    top.to_csv(f"{OUT}/top_features.csv", index=False)
    pd.set_option("display.width", 250)
    print(top.round(3).to_string(index=False))
    json.dump(res, open(f"{OUT}/analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()
