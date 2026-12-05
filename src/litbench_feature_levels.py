"""Sort the SAE features by the level of the text they depend on, and ask where the reader-response signal sits.

    PYTHONPATH=src .venv/bin/python src/litbench_feature_levels.py            # add "describe" to fetch Neuronpedia's descriptions

The same 30,464 LitBench stories were read four ways: as written (first run), without line breaks (flat run), with
their sentences in random order (shuffled run), and as a two-sentence plot summary (summary run). A feature's value
for a story is log(1 + its mean activation over the text). For every feature that fires in at least 5% of the
training stories, four measures say what the feature depends on:

  layout   correlation, over the stories, of its value as written with its value without line breaks.
           Low = the feature depends on the layout.
  order    the same with the shuffled text. Low = it depends on the order of the sentences.
  plot     the same with the plot summary. High = the summary keeps it, so it follows what the story is about.
  whole    share of its variation that lies between stories, not between the five parts of one story (first run).
           High = a property of the whole story; low = something that comes and goes inside a story.

Then, always on the text as written and on the same pairs as src/litbench_story_level.py:
  - each measure splits the features into two halves (low and high) with the same firing rates; one probe per half
    shows which half carries the reader-response signal; three random halves show what a half gives by chance
  - the 200 most extreme features of each kind, alone, against random sets with the same firing rates
  - lists of the most extreme features of each kind

Writes results/litbench_feature_levels/: levels.csv (every feature), top_features.csv, results.json, log.txt.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import litbench_story_level as SL
from common import SEED, spearman
from litbench_story_level import Run, fires, fit, rows_of, say, show_gain
from probe_litbench import CACHE, DATA, MIN_ACTIVE, RES, load_pairs

FCACHE = f"{DATA}/cache/litbench_flat"
OUT = f"{RES}/litbench_feature_levels"
N_TOP, N_RANDOM = 200, 5


def rows_in(cache, keys):
    at = {k: i for i, k in enumerate(open(f"{cache}/keys.txt").read().split())}
    assert all(k in at for k in keys), f"{cache} lacks some of the stories"
    return np.array([at[k] for k in keys])


def level_stats(run, others, cols, block=2048):
    """Per feature, over the stories: mean and SD as written; for each other reading its mean, SD, firing rate and correlation with the text as written."""
    A = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r")
    B = {name: (np.load(f"{cache}/whole_mean.npy", mmap_mode="r"), rows) for name, (cache, rows) in others.items()}
    k, n = len(cols), run.M
    sa, saa = np.zeros(k), np.zeros(k)
    acc = {name: [np.zeros(k) for _ in range(4)] for name in B}                      # sum b, sum b^2, sum a*b, stories where b > 0
    for i in range(0, n, block):
        a = A[run.o[i:i + block]][:, cols].astype(np.float64)
        sa += a.sum(0)
        saa += (a * a).sum(0)
        for name, (M, rows) in B.items():
            b = M[rows[i:i + block]][:, cols].astype(np.float64)
            s = acc[name]
            s[0] += b.sum(0); s[1] += (b * b).sum(0); s[2] += (a * b).sum(0); s[3] += (b > 0).sum(0)
    ma, va = sa / n, np.maximum(saa / n - (sa / n) ** 2, 0)
    out = {"mean_as_written": ma, "sd_as_written": np.sqrt(va)}
    for name, (sb, sbb, sab, nb) in acc.items():
        mb, vb = sb / n, np.maximum(sbb / n - (sb / n) ** 2, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"corr_{name}"] = np.nan_to_num((sab / n - ma * mb) / np.sqrt(va * vb))
            out[f"shift_{name}_in_sd"] = (mb - ma) / np.sqrt(va)
        out[f"fires_in_{name}"] = nb / n
    return out


def part_stats(run, cols, block=512):
    """From the five parts of each story as written: share of a feature's variation that lies between stories, and its mean in each part."""
    SM = np.load(f"{CACHE}/slice_mean.npy", mmap_mode="r")
    k, n = len(cols), run.M
    sm, smm, sw, prof = np.zeros(k), np.zeros(k), np.zeros(k), np.zeros((SM.shape[1], k))
    for i in range(0, n, block):
        b = SM[run.o[i:i + block]][:, :, cols].astype(np.float64)                    # stories x parts x features
        m = b.mean(1)
        sm += m.sum(0)
        smm += (m * m).sum(0)
        sw += b.var(1, ddof=1).sum(0)
        prof += b.sum(0)
    within = sw / n                                                                  # between the parts of one story
    between = np.maximum(smm / n - (sm / n) ** 2 - within / SM.shape[1], 0)          # between stories, less the part noise in a story's mean
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.nan_to_num(between / (between + within))
        slope = np.nan_to_num((prof[-1] - prof[0]) / n / np.sqrt(between + within))
    return share, slope, prof / n


def matched_halves(measure, fire, rng=None, bins=20):
    """True for the half of the features with the higher measure, split inside groups of equal firing rate. With rng: a random half."""
    hi = np.zeros(len(fire), bool)
    order = np.argsort(fire, kind="stable")
    for g in np.array_split(order, bins):
        v = rng.random(len(g)) if rng is not None else measure[g]
        hi[g[np.argsort(v, kind="stable")[len(g) // 2:]]] = True
    return hi


def matched_random(target, fire, rng, bins=20):
    """A random set of features with the same number in each firing-rate group as `target` (an index array), not using its members."""
    order = np.argsort(fire, kind="stable")
    group = np.empty(len(fire), int)
    for b, g in enumerate(np.array_split(order, bins)):
        group[g] = b
    free = np.ones(len(fire), bool)
    free[target] = False
    pick = []
    for b in range(bins):
        need, pool = int((group[target] == b).sum()), np.flatnonzero(free & (group == b))
        pick.append(rng.choice(pool, min(need, len(pool)), replace=False))
    return np.sort(np.concatenate(pick))


def main():
    os.makedirs(OUT, exist_ok=True)
    SL.LOG[0] = f"{OUT}/log.txt"
    open(SL.LOG[0], "w").close()
    t0 = time.time()
    P0, S, _ = load_pairs()
    keys = open(f"{SL.SCACHE}/keys.txt").read().split()
    run = Run(keys, P0, S)
    others = {"flat": (FCACHE, rows_in(FCACHE, keys)), "shuffled": (SL.SCACHE, rows_in(SL.SCACHE, keys)), "summary": (SL.UCACHE, rows_in(SL.UCACHE, keys))}
    fire = fires(CACHE, run.o[run.tr_rows])
    keep = np.flatnonzero(fire >= MIN_ACTIVE)
    say(f"{run.M} stories | pairs {run.counts} | features that fire in at least {MIN_ACTIVE:.0%} of the training stories: {len(keep)}")
    res, scores = {"stories": run.M, "pairs_used": run.counts, "features": int(len(keep)), "models": {}}, {}

    mpath = f"{OUT}/measures.npz"                                                   # the slow part (it reads every story four times): kept for a second run
    if os.path.exists(mpath) and np.array_equal(np.load(mpath)["keep"], keep):
        z = np.load(mpath)
        st, share, slope, prof = {k[3:]: z[k] for k in z.files if k.startswith("st_")}, z["share"], z["slope"], z["prof"]
        say("per-feature measures read from the earlier run of this script")
    else:
        st = level_stats(run, others, keep)
        share, slope, prof = part_stats(run, keep)
        np.savez(mpath, keep=keep, share=share, slope=slope, prof=prof, **{f"st_{k}": v for k, v in st.items()})
        say(f"per-feature measures done ({time.time() - t0:.0f}s)")
    T = pd.DataFrame({"feature": keep, "fires_in": fire[keep], "layout": st["corr_flat"], "order": st["corr_shuffled"], "plot": st["corr_summary"], "whole": share,
                      "shift_without_line_breaks_in_sd": st["shift_flat_in_sd"], "shift_when_shuffled_in_sd": st["shift_shuffled_in_sd"],
                      "fires_in_summaries": st["fires_in_summary"], "last_part_minus_first_in_sd": slope})
    for p in range(prof.shape[0]):
        T[f"mean_in_part_{p + 1}"] = prof[p]
    MEASURES = ["layout", "order", "plot", "whole"]
    res["measures"] = {m: {"median": float(T[m].median()), "tenth_percentile": float(T[m].quantile(0.1)), "ninetieth_percentile": float(T[m].quantile(0.9))} for m in MEASURES}
    say("measures (median, 10th to 90th percentile): " + " | ".join(f"{m} {T[m].median():.2f} ({T[m].quantile(0.1):.2f} to {T[m].quantile(0.9):.2f})" for m in MEASURES))
    cols = MEASURES + ["fires_in"]
    C = T[cols].corr(method="spearman")
    res["rank_correlation_between_measures"] = C.round(3).to_dict()
    say("rank correlation between the measures:\n" + C.round(2).to_string())

    # ---- the probe on every kept feature, text as written
    X = rows_of(np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r"), run.o, keep)
    full = fit(run, "all features", X, res, scores)                                  # X is now standardised on the training stories
    T["weight"] = full["w"]
    d = X[run.te.c.to_numpy()] - X[run.te.r.to_numpy()]
    T["winner_has_more"] = (d > 0).sum(0) / np.maximum((d != 0).sum(0), 1)           # among test pairs where the two stories differ
    del d
    absw = np.abs(T.weight.to_numpy())
    res["weight_vs_measure"] = {m: spearman(absw, T[m].to_numpy()) for m in cols}
    say("rank correlation of the size of a feature's weight with each measure: " + " | ".join(f"{m} {v:+.2f}" for m, v in res["weight_vs_measure"].items()))

    sub = lambda name, idx: fit(run, name, np.ascontiguousarray(X[:, idx]), res, scores)
    f_kept = T.fires_in.to_numpy()

    # ---- halves with equal firing rates
    rng = np.random.default_rng(SEED)
    rand = []
    for i in range(3):
        hi = matched_halves(None, f_kept, rng)
        for side, mask in [("a", hi), ("b", ~hi)]:
            sub(f"random half {i + 1}{side}", np.flatnonzero(mask))
            rand.append(res["models"][f"random half {i + 1}{side}"]["test"]["accuracy"])
    res["random_halves"] = {"accuracies": rand, "mean": float(np.mean(rand)), "lowest": float(min(rand)), "highest": float(max(rand))}
    say(f"random halves: mean {np.mean(rand):.3f}, from {min(rand):.3f} to {max(rand):.3f}")
    res["halves"] = {}
    for m in MEASURES:
        hi = matched_halves(T[m].to_numpy(), f_kept)
        T[f"{m}_half"] = np.where(hi, "high", "low")
        for side, mask in [("high", hi), ("low", ~hi)]:
            sub(f"{m}: {side} half", np.flatnonzero(mask))
        show_gain(run, res, f"{m}: high half minus low half", f"{m}: high half", f"{m}: low half", scores)
        res["halves"][m] = {"share_of_weight_size_in_high_half": float(absw[hi].sum() / absw.sum()),
                            "median_measure_high": float(T[m][hi].median()), "median_measure_low": float(T[m][~hi].median())}
        say(f"   {m}: the high half holds {res['halves'][m]['share_of_weight_size_in_high_half']:.1%} of the summed weight sizes "
            f"(median {m} {res['halves'][m]['median_measure_high']:.2f} against {res['halves'][m]['median_measure_low']:.2f})")

    # ---- the most extreme features of each kind, alone
    kinds = {"depend on layout (lowest layout)": np.argsort(T.layout.to_numpy())[:N_TOP],
             "depend on sentence order (lowest order)": np.argsort(T.order.to_numpy())[:N_TOP],
             "rise most when shuffled": np.argsort(-T.shift_when_shuffled_in_sd.to_numpy())[:N_TOP],
             "depend on sentence order but not on layout": np.flatnonzero((T.layout >= T.layout.median()).to_numpy())[
                 np.argsort(T.order.to_numpy()[(T.layout >= T.layout.median()).to_numpy()])[:N_TOP]],
             "kept by the plot summary (highest plot)": np.argsort(-T["plot"].to_numpy())[:N_TOP],
             "whole-story (highest whole)": np.argsort(-T.whole.to_numpy())[:N_TOP],
             "come and go inside a story (lowest whole)": np.argsort(T.whole.to_numpy())[:N_TOP]}
    res["extreme_sets"] = {}
    for name, idx in kinds.items():
        idx = np.sort(idx)
        sub(f"{N_TOP} that {name}", idx)
        a = res["models"][f"{N_TOP} that {name}"]["test"]
        r = []
        for i in range(N_RANDOM):
            sub(f"random match {i + 1} for: {name}", matched_random(idx, f_kept, rng))
            r.append(res["models"].pop(f"random match {i + 1} for: {name}")["test"]["accuracy"])
            scores.pop(f"random match {i + 1} for: {name}")
        res["extreme_sets"][name] = {"accuracy": a["accuracy"], "ci95": a["ci95"], "random_sets_with_equal_firing_rates": r, "random_mean": float(np.mean(r)),
                                     "median_firing_rate": float(np.median(f_kept[idx])), "share_of_weight_size": float(absw[idx].sum() / absw.sum())}
        say(f">> {N_TOP} features that {name}: test {a['accuracy']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | "
            f"random sets with equal firing rates: mean {np.mean(r):.3f} ({min(r):.3f} to {max(r):.3f})")

    # ---- lists
    desc = SL.descriptions()
    dpath = f"{OUT}/descriptions.json"
    if os.path.exists(dpath):
        desc.update({int(k): v for k, v in json.load(open(dpath)).items()})
    lists = {"lowest layout": T.nsmallest(15, "layout"), "lowest order": T.nsmallest(15, "order"), "rise most when shuffled": T.nlargest(15, "shift_when_shuffled_in_sd"),
             "fall most when shuffled": T.nsmallest(15, "shift_when_shuffled_in_sd"), "highest plot": T.nlargest(15, "plot"), "highest whole": T.nlargest(15, "whole"),
             "lowest whole": T.nsmallest(15, "whole"), "largest weight for winners": T.nlargest(15, "weight"), "largest weight for losers": T.nsmallest(15, "weight")}
    wanted = sorted({int(f) for L in lists.values() for f in L.feature})
    if "describe" in sys.argv:
        from litbench_top_features import compact, fetch
        new = {}
        for f in wanted:
            if f not in desc:
                rec = fetch(f)
                new[f] = " ".join(compact(rec)["description"].split()) if rec else ""
        old = {int(k): v for k, v in json.load(open(dpath)).items()} if os.path.exists(dpath) else {}
        json.dump({str(k): v for k, v in {**old, **new}.items()}, open(dpath, "w"), indent=1)
        desc.update(new)
        say(f"descriptions fetched from Neuronpedia: {len(new)}")
    T["description"] = [desc.get(int(f), "") for f in T.feature]
    show = ["feature", "fires_in", "layout", "order", "plot", "whole", "shift_when_shuffled_in_sd", "weight", "winner_has_more", "description"]
    top = []
    for name, L in lists.items():
        L = T.loc[L.index, show].copy()
        say(f"-- {name}\n" + L.assign(description=L.description.str.slice(0, 70)).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        top.append(L.assign(list=name))
    pd.concat(top).to_csv(f"{OUT}/top_features.csv", index=False)
    T.to_csv(f"{OUT}/levels.csv", index=False)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    pd.DataFrame({"key": keys, **scores}).to_csv(f"{OUT}/scores.csv", index=False)
    say(f"wrote {OUT}/ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
