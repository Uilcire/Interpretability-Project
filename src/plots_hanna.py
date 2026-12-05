"""Is what makes a film plot well rated linked to what human raters call an engaging story in HANNA?

    PYTHONPATH=src .venv/bin/python src/plots_hanna.py        # after plots_analysis.py and litbench_cache.py hanna plots

All texts are read by the same frozen model (layer 12; SAE features and plain activations).

  film, novel   Wikipedia plot summaries (data/plots). Target: r, the rating minus what the controls explain.
  hanna         1,056 short stories (96 prompts x 10 systems and one human), each rated by three people on six
                criteria. Target: the mean rating on each criterion.

Forward: the film probe and the novel probe of plots_transfer.py (same pairs, same fit; their own-kind scores are
printed so they can be checked against results/plots_transfer/results.json) are read on the HANNA stories. Rank
correlation of the probe's score with each of the six ratings, for four views:

  all        all 1,056 stories
  system     the 960 machine stories
  human      the 96 human stories
  leftover   all stories, after removing from both the score and the rating what the story's source (human or which
             system) and its length (log words and its square) predict. Fitted on all stories: a description, not a
             held-out test, and nothing here is trained on HANNA.

HANNA inputs are standardised on HANNA's own training stories ("own scale", as plots_transfer.py does for each kind),
and an SAE feature counts only if it fires in at least 5% of them. "film scale" uses the film texts' mean and SD
instead, so raw coordinates are compared. As a yardstick, 300 random directions over the same inputs are scored too.

Reverse: ridge probes fitted on all HANNA stories (strength chosen by 5-fold cross-validation over prompts) for
Engagement itself and for the leftover of each criterion, read on the test films and novels: rank correlation with r.
The leftover is computed from all stories, so the cross-validated HANNA number is printed only to show the probe works
at home; it is slightly optimistic.

Intervals resample prompts (HANNA) or films / novel authors, 1,000 times. Writes results/plots_hanna/results.json, log.txt.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import HANNA_CRITERIA, SEED, load_hanna, ridge_all
from litbench_story_level import fires, rows_of
from plots_analysis import Boot, ci, fast_spearman
from plots_transfer import LAMS, draw_pairs
from probe_litbench import DATA, MIN_ACTIVE, RES, apply_scale, fit_path, standardise

OUT, PCACHE, HCACHE = f"{RES}/plots_hanna", f"{DATA}/cache/plots", f"{DATA}/cache/hanna"
N_TRAIN, N_VAL = 17123, 4345          # pairs per kind, as in plots_transfer.py
N_RANDOM = 300


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log.txt", "w").close()
    rng, t_start = np.random.default_rng(SEED), time.time()

    # ---- films and novels, and the same random pairs as plots_transfer.py (same generator, same order of draws)
    SC = pd.read_csv(f"{RES}/plots/scores.csv", usecols=["key", "kind", "split", "r"], dtype={"key": str})
    meta = pd.read_csv(f"{DATA}/plots/plots_meta.csv", usecols=["key", "creator"], dtype=str).set_index("key").creator.fillna("")
    at = {k: i for i, k in enumerate(open(f"{PCACHE}/keys.txt").read().split())}
    D, tr, va = {}, {}, {}
    for kind in ["film", "novel"]:
        d = SC[SC.kind == kind].reset_index(drop=True)
        d["cache_row"], d["row"] = d.key.map(at).to_numpy(), np.arange(len(d))
        d["unit"] = d.key if kind == "film" else meta.reindex(d.key).to_numpy()
        d.loc[d.unit == "", "unit"] = d.key
        D[kind] = d
    for kind in D:
        d = D[kind]
        for sp, store, m in [("train", tr, N_TRAIN), ("val", va, N_VAL)]:
            x = d[d.split == sp]
            store[kind] = draw_pairs(x.row.to_numpy(), x.r.to_numpy(), m, rng)
    test = {k: D[k][D[k].split == "test"] for k in D}
    boot = {k: Boot(test[k].unit.to_numpy()) for k in D}
    train_rows = {k: D[k].row[D[k].split == "train"].to_numpy() for k in D}

    # ---- HANNA
    H = load_hanna().reset_index(drop=True)
    hkeys = open(f"{HCACHE}/keys.txt").read().split()
    hpos = pd.Series(np.arange(len(hkeys)), index=hkeys).loc[H["Story ID"].astype(str)].to_numpy()
    h_train = np.flatnonzero(H.split.to_numpy() == "train")
    human, prompts = H.is_human.to_numpy(), H.Prompt.to_numpy()
    lw = H.log_words.to_numpy()
    Z = np.column_stack([pd.get_dummies(H.Model).to_numpy(float), lw - lw.mean(), (lw - lw.mean()) ** 2])
    left = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    Y = {c: H[c].to_numpy(float) for c in HANNA_CRITERIA}
    YL = {c: left(Y[c]) for c in HANNA_CRITERIA}
    views = {"all": np.arange(len(H)), "system": np.flatnonzero(~human), "human": np.flatnonzero(human)}
    hboot = {v: Boot(prompts[i]) for v, i in views.items()}
    say(f"HANNA: {len(H):,} stories, {len(np.unique(prompts))} prompts, {int(human.sum())} human | films {len(D['film']):,} "
        f"(test {len(test['film']):,}), novels {len(D['novel']):,} (test {len(test['novel']):,}) | median words: HANNA {int(np.median(H.words))}")

    def hanna_rows(s):
        """Rank correlation of a score per HANNA story with each rating, in the four views."""
        out, sl = {}, left(s)
        for c in HANNA_CRITERIA:
            row = {}
            for v, i in views.items():
                row[v] = {"spearman": fast_spearman(s[i], Y[c][i]), "ci95": ci(hboot[v].values(s[i], Y[c][i]))}
            row["leftover"] = {"spearman": fast_spearman(sl, YL[c]), "ci95": ci(hboot["all"].values(sl, YL[c]))}
            out[c] = row
        return out

    def show(o):
        for c in HANNA_CRITERIA:
            say(f"      {c:11s} " + " | ".join(f"{v} {o[c][v]['spearman']:+.3f} [{o[c][v]['ci95'][0]:+.3f}, {o[c][v]['ci95'][1]:+.3f}]" for v in ["all", "system", "human", "leftover"]))

    res = {"n": {"hanna": len(H), "films": len(D["film"]), "novels": len(D["novel"]), "test_films": len(test["film"]), "test_novels": len(test["novel"])}}

    for inputs in ["sae", "dense"]:
        say(f"\n======== {inputs} inputs")
        name = "whole_mean" if inputs == "sae" else "dense"
        P, HA = np.load(f"{PCACHE}/{name}.npy", mmap_mode="r"), np.load(f"{HCACHE}/{name}.npy", mmap_mode="r")
        if inputs == "sae":
            kept = {k: fires(PCACHE, D[k].cache_row[D[k].split == "train"].to_numpy()) >= MIN_ACTIVE for k in D}
            kept["hanna"] = fires(HCACHE, hpos[h_train]) >= MIN_ACTIVE
            cols = np.flatnonzero(kept["film"] | kept["novel"] | kept["hanna"])
            say("SAE features that fire in at least 5% of the training texts: " + ", ".join(f"{k} {int(kept[k].sum()):,}" for k in kept)
                + f" | in any {len(cols):,} | film and hanna {int((kept['film'] & kept['hanna']).sum()):,}")
        else:
            kept, cols = None, None

        X, SCALE = {}, {}
        for k in D:
            X[k] = rows_of(P, D[k].cache_row.to_numpy(), cols)
            SCALE[k] = standardise(X[k], train_rows[k])
            if cols is not None:
                X[k][:, ~kept[k][cols]] = 0.0
        Hraw = rows_of(HA, hpos, cols)
        Xh = Hraw.copy()
        standardise(Xh, h_train)
        if cols is not None:
            Xh[:, ~kept["hanna"][cols]] = 0.0

        R = {"forward": {}, "reverse": {}}
        # ---- forward: film and novel probes read on HANNA
        W = {}
        for k in D:
            t0 = time.time()
            w, lam, path = fit_path(X[k], tr[k], va[k], LAMS)
            W[k] = w.astype(np.float32)
            own = {j: fast_spearman((X[j] @ W[k])[test[j].row.to_numpy()], test[j].r.to_numpy()) for j in D}
            say(f"\n{k} probe: lam {lam:.0e} | on test films {own['film']:+.4f}, on test novels {own['novel']:+.4f} | {time.time() - t0:.0f}s")
            Xk = Hraw.copy()                                   # HANNA in the kind's own coordinates
            apply_scale(Xk, *SCALE[k])
            if cols is not None:
                Xk[:, ~kept[k][cols]] = 0.0
            o = {"lam": lam, "own_kind_test": own, "own_scale": hanna_rows(Xh @ W[k]), f"{k}_scale": hanna_rows(Xk @ W[k])}
            say(f"   read on HANNA, own scale:")
            show(o["own_scale"])
            say(f"   read on HANNA, {k} scale:")
            show(o[f"{k}_scale"])
            R["forward"][k] = o
            del Xk

        # ---- yardstick: random directions over the same inputs
        G = np.random.default_rng(SEED + 1).standard_normal((Xh.shape[1], N_RANDOM)).astype(np.float32)
        S = Xh @ G
        rnd = {}
        for c in ["Engagement", "Surprise"]:
            a = np.array([fast_spearman(S[:, j], Y[c]) for j in range(N_RANDOM)])
            b = np.array([fast_spearman(left(S[:, j].astype(float)), YL[c]) for j in range(N_RANDOM)])
            rnd[c] = {"all_95_range": ci(a), "all_mean_abs": float(np.abs(a).mean()), "leftover_95_range": ci(b), "leftover_mean_abs": float(np.abs(b).mean())}
            say(f"   {N_RANDOM} random directions, {c}: all {rnd[c]['all_95_range'][0]:+.3f} to {rnd[c]['all_95_range'][1]:+.3f} (mean size {rnd[c]['all_mean_abs']:.3f}) | "
                f"leftover {rnd[c]['leftover_95_range'][0]:+.3f} to {rnd[c]['leftover_95_range'][1]:+.3f} (mean size {rnd[c]['leftover_mean_abs']:.3f})")
        R["random_directions"] = rnd

        # ---- reverse: HANNA probes read on films and novels
        te_rows = {k: test[k].row.to_numpy() for k in D}
        A = np.vstack([Xh, X["film"][te_rows["film"]], X["novel"][te_rows["novel"]]]).astype(np.float64)
        K = A @ A.T
        nh, nf = len(H), len(te_rows["film"])
        hr, fr, nr = np.arange(nh), nh + np.arange(nf), nh + nf + np.arange(len(te_rows["novel"]))
        _, alphas = ridge_all(K, Y["Engagement"], hr, hr[:2])
        say("")
        rnd_rev = {}
        for k, rows in [("film", fr), ("novel", nr)]:                       # the same random directions, read on the test films and novels
            Sk, yy = A[rows] @ G.astype(np.float64), test[k].r.to_numpy()
            a = np.array([fast_spearman(Sk[:, j], yy) for j in range(N_RANDOM)])
            rnd_rev[k] = {"95_range": ci(a), "mean_abs": float(np.abs(a).mean())}
            say(f"   {N_RANDOM} random directions read on test {k}s: {rnd_rev[k]['95_range'][0]:+.3f} to {rnd_rev[k]['95_range'][1]:+.3f} (mean size {rnd_rev[k]['mean_abs']:.3f})")
        R["random_directions_reverse"] = rnd_rev
        for label, y in [("Engagement itself", Y["Engagement"])] + [(f"{c} leftover", YL[c]) for c in HANNA_CRITERIA]:
            oof = np.zeros((nh, len(alphas)))
            for a, b in GroupKFold(5).split(hr, groups=prompts):
                oof[b] = ridge_all(K, y, a, b, alphas)[0]
            cvs = np.array([fast_spearman(oof[:, j], y) for j in range(len(alphas))])
            j = int(np.nanargmax(cvs))
            o = {"alpha": float(alphas[j]), "edge": j in (0, len(alphas) - 1), "hanna_cv_spearman": float(cvs[j])}
            for k, rows in [("film", fr), ("novel", nr)]:
                p, yy = ridge_all(K, y, hr, rows, alphas[[j]])[0][:, 0], test[k].r.to_numpy()
                o[k] = {"spearman": fast_spearman(p, yy), "ci95": ci(boot[k].values(p, yy))}
            R["reverse"][label] = o
            say(f"   HANNA probe for {label:22s} (at home, cross-validated {o['hanna_cv_spearman']:+.3f}) read on test films {o['film']['spearman']:+.3f} "
                f"[{o['film']['ci95'][0]:+.3f}, {o['film']['ci95'][1]:+.3f}] | novels {o['novel']['spearman']:+.3f} [{o['novel']['ci95'][0]:+.3f}, {o['novel']['ci95'][1]:+.3f}]")
        res[inputs] = R
        del X, Xh, Hraw, A, K

    res["seconds"] = round(time.time() - t_start)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"\nwrote {OUT}/results.json and log.txt ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
