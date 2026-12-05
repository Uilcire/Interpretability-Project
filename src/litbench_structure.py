"""Story structure on LitBench: does it matter where in a story a feature fires?

    PYTHONPATH=src .venv/bin/python src/litbench_structure.py            # all four parts
    PYTHONPATH=src .venv/bin/python src/litbench_structure.py families   # only some: parts position trend families

Run probe_litbench.py first; this script reuses its kept features and its whole-story probe. Every story was
cut into five equal parts, in order. Four questions:

  parts      How well does each fifth of a story, on its own, predict the winner of a pair?
  position   The whole-story probe gives each fifth its own score. Which fifth's score counts most?
  trend      Does a probe improve when it also sees whether each feature rises or falls across the story?
             Control: the same, with the five parts of every story put in a random order.
  families   For the ten feature families found on HANNA (results/feature_families): how much of each family
             does each fifth hold, and where do winners differ from losers?

Writes results/litbench_structure/: results.json, log.txt, scores.csv (one score per story and model),
weights_part_<n>_alone.npz, family_by_part.csv and families_whole.csv.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import probe_litbench as pl
from common import SEED
from probe_litbench import CACHE, LAMS, RES, acc, apply_scale, design, fit_path, firing, gain, load_pairs, report, standardise

PROBE, OUT = f"{RES}/litbench_probe", f"{RES}/litbench_structure"
TREND_MIN_ACTIVE = 0.20                              # trend inputs only for features firing in 20% of training stories
TREND = np.array([-2, -1, 0, 1, 2]) / np.sqrt(10)    # rises across the story: late parts minus early parts
pl.OUT = OUT                                         # so that say() writes this script's log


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


def main(which):
    os.makedirs(OUT, exist_ok=True)
    old = json.load(open(f"{OUT}/results.json")) if os.path.exists(f"{OUT}/results.json") else {}
    say = pl.say
    say(f"\n=== {time.strftime('%Y-%m-%d %H:%M')}  {' '.join(which)}")
    P, S, info = load_pairs()
    tr, va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
    te = P[P.split == "test"]
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    W = np.load(f"{PROBE}/weights_sae_mean.npz")
    keep, N = W["keep"], len(S)
    scores = pd.read_csv(f"{PROBE}/scores.csv")
    assert scores.key.tolist() == S.key.tolist()
    whole = scores["sae_mean"].to_numpy()
    sm = np.load(f"{CACHE}/slice_mean.npy", mmap_mode="r")
    n_parts = sm.shape[1]
    res = dict(old)
    story_scores = pd.read_csv(f"{OUT}/scores.csv").to_dict("series") if os.path.exists(f"{OUT}/scores.csv") else {"key": S.key}

    def fit(name, X, rows_std=True, lams=LAMS):
        t0 = time.time()
        if rows_std:
            standardise(X, tr_rows)
        w, lam, path = fit_path(X, tr, va, lams)
        s = X @ w.astype(np.float32)
        r = report(P, s)
        r.update(inputs=int(X.shape[1]), lam=lam, gain_over_whole_story=gain(P, s, whole))
        res[name] = r
        story_scores[name] = s
        if X.shape[1] == len(keep):
            np.savez_compressed(f"{OUT}/weights_{name.replace(' ', '_')}.npz", w=w, keep=keep, lam=lam)
        g = r["gain_over_whole_story"]
        say(f"{name:26s} inputs {X.shape[1]:6d} | lam {lam:.0e} | val {r['val']['accuracy']:.3f} | test {r['test']['accuracy']:.3f} "
            f"[{r['test']['ci95'][0]:.3f}, {r['test']['ci95'][1]:.3f}] | against whole story {g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | {time.time() - t0:.0f}s")
        return s, w

    if "parts" in which:                # each fifth on its own, with its own weights
        for p in range(1, n_parts + 1):
            fit(f"part {p} alone", design(f"part{p}", CACHE, keep))

    if "position" in which:             # the whole-story probe applied to each fifth
        v = (W["w"] / W["sd"]).astype(np.float32)
        Z = np.empty((N, n_parts), np.float32)
        for i in range(0, N, 1024):
            Z[i:i + 1024] = sm[i:i + 1024][:, :, keep].astype(np.float32) @ v
        d = lambda x: Z[x.c.to_numpy()] - Z[x.r.to_numpy()]
        out = {"same weights, one fifth at a time (test accuracy)": [acc(d(te)[:, p]) for p in range(n_parts)],
               "all fifths counted equally (test accuracy)": acc(d(te).sum(1))}
        # how much each fifth's score counts: 5 weights fitted on the validation pairs, which did not train the probe
        Zs = Z / Z[tr_rows].std(0)
        vpairs = P[P.split == "val"]
        a = fit_path(Zs, va, va, [1e-8])[0]
        _, inv = np.unique(vpairs.group.to_numpy(), return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
        rng, boots = np.random.default_rng(SEED), []
        for _ in range(300):
            idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
            b = fit_path(Zs, (va[0][idx], va[1][idx]), (va[0][idx], va[1][idx]), [1e-8])[0]
            boots.append(b / b.sum())
        out["weight of each fifth (share, fitted on validation pairs)"] = (a / a.sum()).tolist()
        out["weight ci95"] = [np.percentile(boots, 2.5, 0).tolist(), np.percentile(boots, 97.5, 0).tolist()]
        out["fitted weights (test accuracy)"] = acc((Zs[te.c.to_numpy()] - Zs[te.r.to_numpy()]) @ a)
        res["position"] = out
        for p in range(n_parts):
            story_scores[f"whole-story weights, part {p + 1}"] = Z[:, p]
        say("position:", json.dumps(out, indent=1))

    if "trend" in which:                # level, plus how each feature changes across the story
        fire = firing(CACHE, tr_rows)
        cols = keep[fire[keep] >= TREND_MIN_ACTIVE]
        X = np.empty((N, len(keep) + len(cols)), np.float32)
        X[:, :len(keep)] = design("mean", CACHE, keep)
        standardise(X[:, :len(keep)], tr_rows)
        rng = np.random.default_rng(SEED)
        for name, shuffle in [("level + trend", False), ("level + trend, parts shuffled", True)]:
            for i in range(0, N, 1024):
                x = sm[i:i + 1024][:, :, cols].astype(np.float32)
                if shuffle:
                    x = np.take_along_axis(x, rng.permuted(np.tile(np.arange(n_parts), (len(x), 1)), axis=1)[:, :, None], axis=1)
                X[i:i + 1024, len(keep):] = np.einsum("s,nsf->nf", TREND.astype(np.float32), x)
            standardise(X[:, len(keep):], tr_rows)
            fit(name, X, rows_std=False)
        del X

    if "families" in which:
        mem = pd.read_csv(f"{RES}/feature_families/members.csv") if os.path.exists(f"{RES}/feature_families/members.csv") else pd.read_csv("results/feature_families/members.csv")
        names = json.load(open("results/feature_families/names_K10.json"))
        K = int(mem.cofire_K10.max()) + 1
        A = np.zeros((sm.shape[2], K), np.float32)                 # feature -> family, each family's column sums to 1
        A[mem.feature.to_numpy(), mem.cofire_K10.to_numpy()] = 1
        A /= A.sum(0)
        feats = mem.feature.to_numpy()
        # each feature on one scale for all five parts: mean and SD over every part of every training story
        s1, s2 = np.zeros(len(feats)), np.zeros(len(feats))
        for i in range(0, len(tr_rows), 512):
            x = sm[np.sort(tr_rows[i:i + 512])][:, :, feats].astype(np.float64)
            s1 += x.sum((0, 1))
            s2 += (x * x).sum((0, 1))
        n = len(tr_rows) * n_parts
        mu = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 1e-12))
        F = np.empty((N, n_parts, K), np.float32)                  # family score of each part
        Af = A[feats]
        for i in range(0, N, 512):
            F[i:i + 512] = ((sm[i:i + 512][:, :, feats].astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32)) @ Af
        fm, fs = F[tr_rows].mean((0, 1)), F[tr_rows].std((0, 1))   # then each family in units of its own SD
        F = (F - fm) / fs
        Fw = F.mean(1)                                             # whole story: the average of its five parts
        c, r, grp = P.c.to_numpy(), P.r.to_numpy(), P.group.to_numpy()
        rows = []
        prof = F[tr_rows].mean(0)                                  # parts x families: the average shape of a story
        D = (F[c] - F[r]).reshape(len(P), -1)                      # winner minus loser, every pair
        lo, hi = boot_means(D, grp)
        more = ((D > 0) + 0.5 * (D == 0)).astype(float)
        mlo, mhi = boot_means(more, grp)
        for p in range(n_parts):
            for k in range(K):
                j = p * K + k
                rows.append({"family": k, "name": names[str(k)]["name"], "part": p + 1, "average_level_sd": float(prof[p, k]),
                             "winner_minus_loser_sd": float(D[:, j].mean()), "lo": float(lo[j]), "hi": float(hi[j]),
                             "share_winner_has_more": float(more[:, j].mean()), "share_lo": float(mlo[j]), "share_hi": float(mhi[j])})
        pd.DataFrame(rows).to_csv(f"{OUT}/family_by_part.csv", index=False)
        Dw = Fw[c] - Fw[r]
        lo, hi = boot_means(Dw, grp)
        more = ((Dw > 0) + 0.5 * (Dw == 0)).astype(float)
        mlo, mhi = boot_means(more, grp)
        slope = np.einsum("s,nsk->nk", TREND, F)                   # does the family rise across the story?
        Ds = slope[c] - slope[r]
        slo, shi = boot_means(Ds, grp)
        fw = pd.DataFrame({"family": range(K), "name": [names[str(k)]["name"] for k in range(K)], "features": [int((mem.cofire_K10 == k).sum()) for k in range(K)],
                           "winner_minus_loser_sd": Dw.mean(0), "lo": lo, "hi": hi, "share_winner_has_more": more.mean(0), "share_lo": mlo, "share_hi": mhi,
                           "average_rise_sd": slope[tr_rows].mean(0), "winner_minus_loser_rise": Ds.mean(0), "rise_lo": slo, "rise_hi": shi})
        fw.to_csv(f"{OUT}/families_whole.csv", index=False)
        say("families, whole story (all pairs; winner minus loser in SD, share of pairs where the winner has more):")
        for _, q in fw.iterrows():
            say(f"  {q['name'][:46]:46s} {q.winner_minus_loser_sd:+.3f} [{q.lo:+.3f}, {q.hi:+.3f}] | {q.share_winner_has_more:.3f} [{q.share_lo:.3f}, {q.share_hi:.3f}] "
                f"| rise {q.average_rise_sd:+.2f}, winner minus loser rise {q.winner_minus_loser_rise:+.3f} [{q.rise_lo:+.3f}, {q.rise_hi:+.3f}]")
        t = pd.DataFrame(rows)
        say("average level by part (SD):\n" + t.pivot(index="name", columns="part", values="average_level_sd").round(2).to_string())
        say("winner minus loser by part (SD):\n" + t.pivot(index="name", columns="part", values="winner_minus_loser_sd").round(3).to_string())
        fit("10 families, whole story", Fw.copy(), lams=[1e-4])       # few inputs, so the penalty hardly matters
        fit("10 families x 5 parts", F.reshape(N, -1).copy(), lams=[1e-4])

    pd.DataFrame(story_scores).to_csv(f"{OUT}/scores.csv", index=False)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["parts", "position", "trend", "families"])
