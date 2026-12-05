"""Order run: three additions made on 3 December 2026 AFTER the results were read. None of them is among the measures
fixed before the run, so they count as follow-up checks, not as planned tests.

    PYTHONPATH=src .venv/bin/python src/litbench_order_extra.py [picture] [plot] [plotcheck] [slowpath]

picture   numbers for a figure of the story path: how alike two of the 20 parts of a story are, by how far apart they
          are in the story (mean cosine of the centred parts), as written and with the sentences shuffled
plot      can the story means of the slow features predict the judges' plot answers? Slow, fast and both features of
          the Temporal SAE next to Gemma Scope and the dense mean; held-out, 5 folds over the judged pairs (the method
          of litbench_claims_analysis.py); from the text as written and from the shuffled text
plotcheck is the lead of slow over fast features in 'plot' a matter of story length? Each input's held-out score in a
          logistic model of the judges' choice with length held fixed; slow and fast in one model; pairs close in length
slowpath  the five path measures of part 3 computed on the slow features in 20 parts (instead of the raw activations),
          against the same targets with the same explore-then-confirm rule

Writes results/litbench_order/: extra_picture.json, extra_plot.json, extra_plot.csv, extra_plotcheck.json, slowpath.json, relate_slowpath.csv,
a log for each, and new "slow path: ..." columns in measures.csv.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import litbench_claims_analysis as ca
import litbench_order_analysis as oa
import litbench_story_level as sl
from litbench_order_analysis import N_FEAT, N_SLOW, N_WIN, OC, OUT, SEED, SRC
from litbench_story_level import rows_of
from probe_litbench import DATA, MIN_ACTIVE, RES

say = sl.say


def start(name):
    sl.LOG[0] = f"{OUT}/log_extra_{name}.txt"
    open(sl.LOG[0], "w").close()


def long_enough(data):
    """The stories of the path measures: read both ways, not cut at 4,096 tokens, 200 tokens or more."""
    m = data.meta
    return ~(m["truncated"][:data.B] | (m["n_tokens_shuf"].astype(np.int64) >= 4095)) & (m["n_tokens"][:data.B].astype(np.int64) >= 200)


# ---------------------------------------------------------------- picture

def part_picture(data):
    start("picture")
    say("======== picture (added): how alike two parts of a story are, by how far apart they are")
    B, tr = data.B, np.sort(data.run.tr_rows)
    win, win_s = data.open("win"), data.open("win_shuf")
    s, n = np.zeros(win.shape[2]), 0
    for i in range(0, len(tr), 512):
        A = np.asarray(win[tr[i:i + 512]], np.float64).reshape(-1, win.shape[2])
        s += A.sum(0); n += len(A)
    mu = (s / n).astype(np.float32)
    ok = long_enough(data)
    G = {k: np.zeros((N_WIN, N_WIN)) for k in ["as written", "shuffled"]}
    nov = {k: np.zeros(N_WIN - 1) for k in G}
    for i in range(0, B, 512):
        m = ok[i:i + 512]
        for k, src in [("as written", win), ("shuffled", win_s)]:
            W = (np.asarray(src[i:min(i + 512, B)], np.float32) - mu)[m]
            U = oa.unit(W)
            G[k] += np.einsum("nsh,nth->nst", U, U).sum(0)
            cum = np.cumsum(W, 1)
            nov[k] += np.stack([1 - (oa.unit(W[:, t]) * oa.unit(cum[:, t - 1] / t)).sum(-1) for t in range(1, N_WIN)], 1).sum(0)
    N = int(ok.sum())
    res = {"stories": N, "note": "mean over stories of the cosine of two parts, after subtracting the training stories' mean part"}
    iu = np.triu_indices(N_WIN, 1)
    for k in G:
        g = G[k] / N
        res[k] = {"cosine_by_parts_apart": [float(np.diagonal(g, d).mean()) for d in range(1, N_WIN)],
                  "cosine_with_first_part": [float(v) for v in g[0, 1:]],
                  "cosine_with_last_part": [float(v) for v in g[-1, :-1]],
                  "distance_from_mean_of_earlier_parts": [float(v) for v in nov[k] / N],
                  "check_spread": float(1 - g[iu].mean())}
        r = res[k]
        say(f"\n{k} ({N} stories) | check: spread {r['check_spread']:.3f} (the path part reports 0.803 as written, 0.685 shuffled)")
        say("   parts apart          " + " ".join(f"{d:5d}" for d in range(1, N_WIN)))
        say("   cosine               " + " ".join(f"{v:5.2f}" for v in r["cosine_by_parts_apart"]))
        say("   part                 " + " ".join(f"{d:5d}" for d in range(2, N_WIN + 1)))
        say("   cosine with part 1   " + " ".join(f"{v:5.2f}" for v in r["cosine_with_first_part"]))
        say("   distance from earlier" + " ".join(f"{v:5.2f}" for v in r["distance_from_mean_of_earlier_parts"]))
    json.dump(res, open(f"{OUT}/extra_picture.json", "w"), indent=1)
    say(f"wrote {OUT}/extra_picture.json")


# ---------------------------------------------------------------- plot: story means of slow features against the judges

def plot_inputs(data):
    """The judged pairs and, for their stories, each kind of input as written and shuffled (rows in the order of st)."""
    run, B = data.run, data.B
    T, Ts = data.open("tsae_mean"), data.open("tsae_mean_shuf")
    tr = np.sort(run.tr_rows)
    fire = np.zeros(N_FEAT)
    for i in range(0, len(tr), 1024):
        fire += (np.asarray(T[tr[i:i + 1024]]) > 0).sum(0)
    keep = np.flatnonzero(fire / len(tr) >= MIN_ACTIVE)
    slow, fast = keep[keep < N_SLOW], keep[keep >= N_SLOW]
    say(f"Temporal SAE features active in at least {MIN_ACTIVE:.0%} of the training stories: slow {len(slow)}, fast {len(fast)} (the slow part reports 2204 and 4477)")

    targets = oa.claims_targets(data)
    st = np.unique(np.concatenate([np.concatenate([t["c"], t["r"]]) for t in targets.values()]))
    assert st.max() < B, "a judged story was not read both ways"
    loc = np.full(data.M, -1)
    loc[st] = np.arange(len(st))
    Tw, Tsh = np.log1p(np.asarray(T[st], np.float32)), np.log1p(np.asarray(Ts[st], np.float32))
    L = lambda cache, name: np.load(f"{DATA}/cache/{cache}/{name}.npy", mmap_mode="r")
    at_s = {k: i for i, k in enumerate(open(f"{DATA}/cache/litbench_shuffled/keys.txt").read().split())}
    rs = np.array([at_s[data.keys[i]] for i in st])
    keep_g = np.load(f"{RES}/litbench_probe/weights_sae_mean.npz")["keep"]
    X = {"temporal slow": (Tw[:, slow], Tsh[:, slow]), "temporal fast": (Tw[:, fast], Tsh[:, fast]), "temporal both": (Tw[:, keep], Tsh[:, keep]),
         "Gemma Scope": (rows_of(L("litbench", "whole_mean"), run.o[st], keep_g), rows_of(L("litbench_shuffled", "whole_mean"), rs, keep_g)),
         "dense mean": (rows_of(L("litbench", "dense"), run.o[st]), rows_of(L("litbench_shuffled", "dense"), rs))}
    return X, loc, targets, st


def part_plot(data):
    start("plot")
    say("======== plot (added): can the story means of slow features predict the judges' plot answers?")
    run = data.run
    rng = np.random.default_rng(SEED)
    X, loc, targets, st = plot_inputs(data)
    say(f"{len(st)} judged stories | inputs: " + ", ".join(f"{k} {v[0].shape[1]}" for k, v in X.items()))
    probe, words = data.sc.sae_mean.to_numpy(), run.log_words
    res, rows = {"stories": int(len(st)), "inputs": {k: int(v[0].shape[1]) for k, v in X.items()}, "targets": {}}, []
    pct = lambda v, c: f"{100 * v:4.1f}% [{100 * c[0]:.1f}, {100 * c[1]:.1f}]"
    dif = lambda v, c: f"{100 * v:+.1f} [{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
    for name, t in targets.items():
        t0 = time.time()
        c, r = t["c"], t["r"]
        out = {"n": int(len(c))}
        for label, v in [("the longer story", words), ("the story the vote probe prefers", probe)]:
            a, ci = ca.share_ci((v[c] > v[r]) + 0.5 * (v[c] == v[r]), rng)
            out[label] = {"accuracy": a, "ci95": ci}
        hit = {}
        for k, (Xa, Xs) in X.items():
            for text, M in [("as written", Xa), ("shuffled", Xs)]:
                hit[k, text] = (ca.cv_margins(M, loc[c], loc[r], SEED) > 0).astype(float)
                a, ci = ca.share_ci(hit[k, text], rng)
                out[f"{k}, {text}"] = {"accuracy": a, "ci95": ci}
        for a_, b_ in [("temporal slow", "temporal fast"), ("temporal slow", "Gemma Scope"), ("temporal slow", "dense mean"), ("temporal both", "temporal fast")]:
            d, ci = ca.share_ci(hit[a_, "as written"] - hit[b_, "as written"], rng)
            out[f"{a_} minus {b_}"] = {"difference": d, "ci95": ci}
        for k in X:
            d, ci = ca.share_ci(hit[k, "shuffled"] - hit[k, "as written"], rng)
            out[f"{k}, shuffled minus as written"] = {"difference": d, "ci95": ci}
        d = (hit["temporal slow", "shuffled"] - hit["temporal slow", "as written"]) - (hit["temporal fast", "shuffled"] - hit["temporal fast", "as written"])
        v, ci = ca.share_ci(d, rng)
        out["loss of slow minus loss of fast"] = {"difference": v, "ci95": ci}
        res["targets"][name] = out
        say(f"\n{name} (n {out['n']}; {time.time() - t0:.0f}s)")
        say(f"   baselines: the longer story {pct(**_ac(out['the longer story']))} | the story the vote probe prefers {pct(**_ac(out['the story the vote probe prefers']))}")
        for k in X:
            g = out[f"{k}, shuffled minus as written"]
            say(f"   {k:14s} as written {pct(**_ac(out[f'{k}, as written']))} | shuffled {pct(**_ac(out[f'{k}, shuffled']))} | difference {dif(g['difference'], g['ci95'])}")
        for k in ["temporal slow minus temporal fast", "temporal slow minus Gemma Scope", "temporal slow minus dense mean", "temporal both minus temporal fast", "loss of slow minus loss of fast"]:
            say(f"   {k:36s} {dif(out[k]['difference'], out[k]['ci95'])}")
        rows.append({"target": name, "n": out["n"], "longer story": out["the longer story"]["accuracy"], "vote probe": out["the story the vote probe prefers"]["accuracy"],
                     **{f"{k}, {text}": out[f"{k}, {text}"]["accuracy"] for k in X for text in ["as written", "shuffled"]},
                     "slow minus fast": out["temporal slow minus temporal fast"]["difference"], "slow minus fast lo": out["temporal slow minus temporal fast"]["ci95"][0],
                     "slow minus fast hi": out["temporal slow minus temporal fast"]["ci95"][1]})
    pd.DataFrame(rows).to_csv(f"{OUT}/extra_plot.csv", index=False, float_format="%.4g")
    json.dump(res, open(f"{OUT}/extra_plot.json", "w"), indent=1)
    say(f"\nwrote {OUT}/extra_plot.json and extra_plot.csv")


# ---------------------------------------------------------------- plotcheck: is the lead of slow features a matter of length?

def part_plotcheck(data):
    start("plotcheck")
    say("======== plotcheck (added): is the lead of slow over fast features for the judges' plot answers a matter of story length?")
    run = data.run
    rng = np.random.default_rng(SEED)
    X, loc, targets, st = plot_inputs(data)
    names = ["temporal slow", "temporal fast", "Gemma Scope", "dense mean"]
    words, probe = run.log_words, data.sc.sae_mean.to_numpy()
    zl, zp = oa.zs(words, st), oa.zs(probe, st)
    pct = lambda v, c: f"{100 * v:4.1f}% [{100 * c[0]:.1f}, {100 * c[1]:.1f}]"

    def coef(D, n_boot=1000):
        """Coefficients of a logistic model of the judges' choice (rows: the story with more minus the other), intervals from resampling pairs."""
        bs = np.array([oa.logit_coef(D[i]) for i in rng.integers(0, len(D), (n_boot, len(D)))])
        return oa.logit_coef(D), np.percentile(bs, [2.5, 97.5], axis=0)

    res = {"targets": {}}
    together = [k for k in targets if k.startswith("the eight together")][0]
    c, r = targets[together]["c"], targets[together]["r"]
    use = words[c] != words[r]
    cl, rl = np.where(words[c] > words[r], c, r)[use], np.where(words[c] > words[r], r, c)[use]
    res["which story of a pair is longer"] = {"n": int(use.sum())}
    say(f"\n-- can each input tell which story of a judged pair is the longer one? (held-out, 5 folds, {int(use.sum())} pairs)")
    for k in names:
        a, ci = ca.share_ci((ca.cv_margins(X[k][0], loc[cl], loc[rl], SEED) > 0).astype(float), rng)
        res["which story of a pair is longer"][k] = {"accuracy": a, "ci95": ci}
        say(f"   {k:14s} {pct(a, ci)}")

    say("\n-- per plot question: the held-out score of each input in a logistic model of the judges' choice, per SD of the score:")
    say("   alone | with the stories' length | with length and the vote probe's score. Then slow and fast in one model with length.")
    say("   'close in length' = pairs whose longer story has at most 15% more words")
    for name, t in targets.items():
        c, r = t["c"], t["r"]
        m = {k: ca.cv_margins(X[k][0], loc[c], loc[r], SEED) for k in names}
        z = {k: m[k] / m[k].std() for k in names}
        dl, dp = zl[c] - zl[r], zp[c] - zp[r]
        near = np.abs(words[c] - words[r]) <= np.log(1.15)
        out = {"n": int(len(c)), "n_close_in_length": int(near.sum())}
        say(f"\n{name} (n {len(c)}; close in length {int(near.sum())})")
        for k in names:
            row = {}
            for label, D in [("alone", z[k][:, None]), ("length fixed", np.column_stack([z[k], dl])), ("length and vote probe fixed", np.column_stack([z[k], dl, dp]))]:
                b, ci = coef(D)
                row[label] = {"coef": float(b[0]), "ci95": ci[:, 0].tolist()}
            a, ci = ca.share_ci((m[k][near] > 0).astype(float), rng)
            row["accuracy on pairs close in length"] = {"accuracy": a, "ci95": ci}
            out[k] = row
            f = lambda o: f"{o['coef']:+.2f} [{o['ci95'][0]:+.2f}, {o['ci95'][1]:+.2f}]"
            say(f"   {k:14s} alone {f(row['alone'])} | length fixed {f(row['length fixed'])} | length and vote probe fixed {f(row['length and vote probe fixed'])} | close in length {pct(a, ci)}")
        b, ci = coef(np.column_stack([z["temporal slow"], z["temporal fast"], dl]))
        out["slow and fast in one model with length"] = {"slow": float(b[0]), "slow_ci95": ci[:, 0].tolist(), "fast": float(b[1]), "fast_ci95": ci[:, 1].tolist(), "length": float(b[2]), "length_ci95": ci[:, 2].tolist()}
        d, dci = ca.share_ci((m["temporal slow"][near] > 0).astype(float) - (m["temporal fast"][near] > 0).astype(float), rng)
        out["slow minus fast on pairs close in length"] = {"difference": d, "ci95": dci}
        say(f"   slow and fast in one model with length: slow {b[0]:+.2f} [{ci[0, 0]:+.2f}, {ci[1, 0]:+.2f}], fast {b[1]:+.2f} [{ci[0, 1]:+.2f}, {ci[1, 1]:+.2f}], length {b[2]:+.2f} [{ci[0, 2]:+.2f}, {ci[1, 2]:+.2f}]"
            f" | slow minus fast on pairs close in length {100 * d:+.1f} [{100 * dci[0]:+.1f}, {100 * dci[1]:+.1f}]")
        res["targets"][name] = out
    json.dump(res, open(f"{OUT}/extra_plotcheck.json", "w"), indent=1)
    say(f"\nwrote {OUT}/extra_plotcheck.json")


def _ac(o):
    return {"v": o["accuracy"], "c": o["ci95"]}


# ---------------------------------------------------------------- slowpath: the path measures on the slow features

def slow_cache(data):
    """The slow features in 20 parts of the stories read both ways (as written and shuffled) and the training stories' mean part."""
    if os.path.exists(f"{OC}/tsae_win_done.json"):
        return
    files, B = sorted(glob.glob(f"{SRC}/chunk_*.npz")), data.B
    mm = lambda name: np.lib.format.open_memmap(f"{OC}/{name}.npy", mode="w+", dtype=np.float16, shape=(B, N_WIN, N_SLOW))
    a, sh = mm("tsae_win_both"), mm("tsae_win_shuf")
    is_tr = np.zeros(data.M, bool)
    is_tr[data.run.tr_rows] = True
    s, n, seen, t0 = np.zeros(N_SLOW), 0, 0, time.time()
    for k, f in enumerate(files):
        with np.load(f) as z:
            order, b = z["order"], int(z["both"].sum())
            W = z["tsae_win"]
            if b:
                assert z["both"][:b].all() and order[:b].max() < B
                a[order[:b]], sh[order[:b]] = W[:b], z["tsae_win_shuf"]
                seen += b
            m = is_tr[order]
            if m.any():
                A = np.log1p(W[m].astype(np.float32)).reshape(-1, N_SLOW)
                s += A.sum(0, dtype=np.float64); n += len(A)
        if k % 20 == 19 or k == len(files) - 1:
            print(f"  {k + 1}/{len(files)} files | {time.time() - t0:.0f}s", flush=True)
    assert seen == B and np.isfinite(s).all()
    a.flush(); sh.flush()
    np.save(f"{OC}/tsae_win_train_mean.npy", s / n)
    json.dump({"stories": B, "training_parts": int(n)}, open(f"{OC}/tsae_win_done.json", "w"))


def part_slowpath(data):
    start("slowpath")
    say("======== slowpath (added): the path measures of part 3 on the slow features of the Temporal SAE, in 20 parts")
    slow_cache(data)
    B = data.B
    A_, S_ = np.load(f"{OC}/tsae_win_both.npy", mmap_mode="r"), np.load(f"{OC}/tsae_win_shuf.npy", mmap_mode="r")
    mu = np.load(f"{OC}/tsae_win_train_mean.npy").astype(np.float32)
    ok = long_enough(data)
    names = ["step", "spread", "order ratio", "novelty, late minus early", "return"]
    A, Sh = {k: np.full(B, np.nan) for k in names}, {k: np.full(B, np.nan) for k in names}
    for i in range(0, B, 512):
        for dst, src in [(A, A_), (Sh, S_)]:
            pm = oa.path_measures(np.log1p(np.asarray(src[i:min(i + 512, B)], np.float32)) - mu)
            for k in names:
                dst[k][i:i + 512] = pm[k]
    for d in (A, Sh):
        for k in names:
            d[k][~ok] = np.nan
    res = {"stories": int(ok.sum()), "inputs": "log(1 + mean of each of the 3,276 slow features in a part), minus the training stories' mean part"}
    say(f"\n-- levels (cosine distances between parts of log(1 + slow features), after subtracting the training stories' mean part); {int((~ok).sum())} stories left out")
    Mx = {}
    for k in names:
        oa.describe(data, f"{k}, as written", A[k], res)
        oa.describe(data, f"{k}, shuffled", Sh[k], res)
        Mx[f"{k}, as written minus shuffled"] = A[k] - Sh[k]
        oa.describe(data, f"{k}, as written minus shuffled", Mx[f"{k}, as written minus shuffled"], res)
    old = pd.read_csv(f"{OUT}/measures.csv")
    assert (old.key.to_numpy() == np.array(data.keys[:B])).all()
    res["correlation_with_the_same_measure_on_the_raw_activations"] = {}
    say("\n-- the same measure on the raw activations (part 3) against this one, over stories (Spearman; as written minus shuffled)")
    for k in names:
        d = old[f"path: {k}, as written"] - old[f"path: {k}, shuffled"]
        rho = float(pd.Series(Mx[f"{k}, as written minus shuffled"]).corr(d, method="spearman"))
        res["correlation_with_the_same_measure_on_the_raw_activations"][k] = rho
        say(f"   {k:28s} {rho:+.2f}")
    oa.relate_all(data, Mx, "slowpath", res)
    oa.save_measures(data, {**{f"{k}, as written": A[k] for k in names}, **{f"{k}, shuffled": Sh[k] for k in names}}, "slow path")
    oa.finish("slowpath", res)


def main():
    parts = [a for a in sys.argv[1:] if a in ("picture", "plot", "plotcheck", "slowpath")] or ["picture", "plot", "plotcheck", "slowpath"]
    start("load")
    data = oa.Data()
    for p in parts:
        t0 = time.time()
        {"picture": part_picture, "plot": part_plot, "plotcheck": part_plotcheck, "slowpath": part_slowpath}[p](data)
        say(f"({p}: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
