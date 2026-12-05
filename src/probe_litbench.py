"""Pairwise probes on LitBench: of two stories written for the same prompt, which got more upvotes?

    PYTHONPATH=src .venv/bin/python src/litbench_cache.py     # once, after the feature files are downloaded
    PYTHONPATH=src .venv/bin/python src/probe_litbench.py

Every model gives a story one score, a weighted sum of its inputs; the story with the higher score is
predicted to win. Weights are fitted on the training pairs (logistic loss on the score difference, with an
L2 penalty whose strength is chosen on the validation pairs) and scored once on the test pairs. Prompts
never cross splits. Pairs whose prompt is also a HANNA prompt are left out, so that the scores can then be
tested on HANNA's stories without having seen them.

Writes results/litbench_probe/: results.json, log.txt, scores.csv (one score per story and model),
weights_<model>.npz, top_features.csv and hanna_transfer.csv.
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from common import FEATURES, HANNA_CRITERIA, cluster_ci, load_hanna, spearman, text_features
from litbench_features import story_key

DATA, RES = os.environ.get("CS230_DATA", "data"), os.environ.get("CS230_RESULTS", "results")
CACHE, HCACHE, OUT = f"{DATA}/cache/litbench", f"{DATA}/cache/hanna", f"{RES}/litbench_probe"
SRC = f"{DATA}/features/litbench_L12_16k_slices"
MIN_ACTIVE = 0.05                      # keep SAE features that fire in at least 5% of training stories
LAMS = np.logspace(1, -4, 11)          # L2 strengths, tried from strong to weak
MARKERS = {                            # text left by Reddit, not by the story; same patterns as audit_litbench.py
    "edit_note": r"(?i)\bedit\s*:", "markdown_emphasis": r"\*[^*\n]+\*", "link": r"https?://|\]\(",
    "horizontal_rule": r"(?m)^\s*(?:---+|\*\*\*+)\s*$", "reddit_ref": r"(?i)r/\w+|\breddit\b",
    "thanks_for_reading": r"(?i)thanks? (?:you )?for reading|first (?:post|time|story)|gold",
}
NOTES = ["edit_note", "link", "reddit_ref", "thanks_for_reading"]   # a pair is "clean" if neither story has any
norm_prompt = lambda s: re.sub(r"[^a-z0-9]+", "", re.sub(r"^\s*\[[^\]]{1,8}\]\s*", "", s.lower()))[:60]


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def acc(margin):
    """Share of pairs with the winner scored higher; an exact tie counts as half."""
    return float(((margin > 0) + 0.5 * (margin == 0)).mean())


def load_pairs():
    """P: one row per usable pair (c, r = row numbers of the chosen and rejected story). S: one row per story."""
    keys = open(f"{CACHE}/keys.txt").read().split()
    at = {k: i for i, k in enumerate(keys)}
    raw = pd.read_parquet("data/litbench/train.parquet")
    pk = pd.read_csv(f"{SRC}/pairs_keys.csv")
    d = raw.iloc[pk.row.to_numpy()].reset_index(drop=True)
    P = pk.assign(gap_h=(d.chosen_timestamp - d.rejected_timestamp).dt.total_seconds().to_numpy() / 3600,
                  prompt_key=d.prompt.map(norm_prompt).to_numpy())
    texts = pd.concat([d.chosen_story.set_axis(pk.chosen_key), d.rejected_story.set_axis(pk.rejected_key)])
    texts = texts[~texts.index.duplicated()]
    assert story_key(texts.iloc[0]) == texts.index[0], "pairs_keys.csv does not match data/litbench/train.parquet"
    hanna = {norm_prompt(p) for p in pd.read_csv("data/hanna/annotations.csv", usecols=["Prompt"]).Prompt.unique()}
    in_hanna = P.group.isin(set(P.group[P.prompt_key.isin(hanna)]))
    saved = P.chosen_key.isin(at) & P.rejected_key.isin(at)
    info = {"pairs_in_file": len(P), "pairs_not_saved": int((~saved).sum()), "pairs_dropped_hanna_prompt": int((saved & in_hanna).sum())}
    P = P[saved & ~in_hanna].reset_index(drop=True)
    P["c"], P["r"] = P.chosen_key.map(at).to_numpy(), P.rejected_key.map(at).to_numpy()

    S = pd.DataFrame({"key": keys})
    t = texts.reindex(keys)
    have = t.notna().to_numpy()
    f = text_features(t[have], "data/litbench/features.parquet")
    for k in FEATURES + ["words"]:
        S[k] = np.nan
        S.loc[have, k] = t[have].map(f[k]).to_numpy(float)
    for k, pat in MARKERS.items():
        S[k] = 0.0
        S.loc[have, k] = t[have].str.contains(pat, regex=True).to_numpy(float)
    S["split"] = None
    for sp in ["train", "val", "test"]:
        x = P[P.split == sp]
        S.loc[np.union1d(x.c, x.r), "split"] = sp
    P["word_gap"] = (S.words.to_numpy()[P.c] - S.words.to_numpy()[P.r])
    note = S[NOTES].to_numpy().any(1)
    P["clean"] = ~(note[P.c] | note[P.r])
    info.update({s: int((P.split == s).sum()) for s in ["train", "val", "test"]})
    return P, S, info


# ---------------------------------------------------------------- inputs

def take(arr, cols, block=2048):
    """arr[:, cols] as 32-bit floats, read from disk a block of rows at a time."""
    out = np.empty((arr.shape[0], len(cols)), np.float32)
    for i in range(0, arr.shape[0], block):
        out[i:i + block] = arr[i:i + block][:, cols]
    return out


def firing(cache, rows, block=2048):
    """Share of the given stories in which each SAE feature fires at least once."""
    wx = np.load(f"{cache}/whole_max.npy", mmap_mode="r")
    n = np.zeros(wx.shape[1])
    for i in range(0, len(rows), block):
        n += (wx[rows[i:i + block]] > 0).sum(0)
    return n / len(rows)


def design(kind, cache, keep):
    """Raw inputs for every story of a cache folder. `keep` lists the SAE features used."""
    L = lambda name: np.load(f"{cache}/{name}.npy", mmap_mode="r")
    if kind == "dense":
        return take(L("dense"), np.arange(L("dense").shape[1]))
    if kind == "mean":
        return take(L("whole_mean"), keep)
    if kind == "max":
        return take(L("whole_max"), keep)
    if kind == "mean+max":
        wm, wx = L("whole_mean"), L("whole_max")
        out = np.empty((wm.shape[0], 2 * len(keep)), np.float32)
        for i in range(0, wm.shape[0], 2048):
            out[i:i + 2048, :len(keep)], out[i:i + 2048, len(keep):] = wm[i:i + 2048][:, keep], wx[i:i + 2048][:, keep]
        return out
    sm, st = L("slice_mean"), np.load(f"{cache}/slice_tokens.npy")
    if kind.startswith("part"):                      # one fifth of the story on its own: part1 ... part5
        s = int(kind[4:]) - 1
        out = np.empty((sm.shape[0], len(keep)), np.float32)
        for i in range(0, sm.shape[0], 2048):
            out[i:i + 2048] = sm[i:i + 2048, s][:, keep]
        return out
    if kind == "middle":                             # parts 2-4 pooled: blind to notes at the very start or end
        out = np.empty((sm.shape[0], len(keep)), np.float32)
        for i in range(0, sm.shape[0], 1024):
            w = st[i:i + 1024, 1:4].astype(np.float32)
            w /= np.maximum(w.sum(1, keepdims=True), 1)
            out[i:i + 1024] = np.log1p(np.einsum("ns,nsf->nf", w, np.expm1(sm[i:i + 1024, 1:4][:, :, keep].astype(np.float32))))
        return out
    raise ValueError(kind)


def standardise(A, rows, block=2048):
    """In place: subtract the mean and divide by the SD of the rows given (the training stories)."""
    s, ss = np.zeros(A.shape[1]), np.zeros(A.shape[1])
    for i in range(0, len(rows), block):
        b = A[rows[i:i + block]].astype(np.float64)
        s += b.sum(0)
        ss += (b * b).sum(0)
    mu = s / len(rows)
    sd = np.sqrt(np.maximum(ss / len(rows) - mu ** 2, 0))
    sd[sd < 1e-6] = 1.0
    apply_scale(A, mu, sd)
    return mu, sd


def apply_scale(A, mu, sd, block=4096):
    mu, sd = mu.astype(np.float32), sd.astype(np.float32)
    for i in range(0, len(A), block):
        A[i:i + block] -= mu
        A[i:i + block] /= sd


# ---------------------------------------------------------------- fitting

def fit_path(X, tr, va, lams=LAMS, maxiter=400):
    """Weights w for story scores X @ w, minimising the mean of log(1 + exp(-(score_chosen - score_rejected)))
    over the training pairs plus lam/2 |w|^2. Tries lam from strong to weak, each start from the last solution,
    and stops once the validation loss has risen twice in a row. Returns the weights with the lowest validation loss.
    """
    (c, r), N = tr, X.shape[0]

    def f(w, lam):
        s = X @ w.astype(np.float32)
        m = (s[c] - s[r]).astype(np.float64)
        g = -expit(-m) / len(c)
        v = (np.bincount(c, g, N) - np.bincount(r, g, N)).astype(np.float32)
        return np.logaddexp(0, -m).mean() + 0.5 * lam * (w @ w), (X.T @ v).astype(np.float64) + lam * w

    w, best, worse, path = np.zeros(X.shape[1]), None, 0, []
    for lam in lams:
        t0 = time.time()
        o = minimize(f, w, args=(lam,), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-10, gtol=1e-6))
        w = o.x
        s = X @ w.astype(np.float32)
        m = (s[va[0]] - s[va[1]]).astype(np.float64)
        row = dict(lam=float(lam), val_loss=float(np.logaddexp(0, -m).mean()), val_acc=acc(m), iters=int(o.nit), seconds=round(time.time() - t0, 1))
        path.append(row)
        if best is None or row["val_loss"] < best[0]:
            best, worse = (row["val_loss"], float(lam), w.copy()), 0
        else:
            worse += 1
            if worse == 2:
                break
    return best[2], best[1], path


def report(P, s):
    """Accuracy of story scores s on the validation and test pairs, with intervals that resample prompts."""
    out = {}
    for sp in ["val", "test"]:
        x = P[P.split == sp]
        m = s[x.c.to_numpy()] - s[x.r.to_numpy()]
        out[sp] = {"n": len(x), "accuracy": acc(m), "ci95": cluster_ci(x.group.to_numpy(), lambda i: acc(m[i]))}
    x = P[P.split == "test"]
    m = s[x.c.to_numpy()] - s[x.r.to_numpy()]
    sub = {"clean (no Reddit notes in either story)": x.clean.to_numpy(), "has a Reddit note": ~x.clean.to_numpy()}
    ad = x.word_gap.abs().to_numpy()
    sub.update({f"length gap {lab} words": (ad >= a) & (ad < b) for lab, a, b in [("<100", 0, 100), ("100-300", 100, 300), ("300+", 300, 1e9)]})
    sub.update({f"posted {lab} apart": (x.gap_h.to_numpy() >= a) & (x.gap_h.to_numpy() < b) for lab, a, b in [("<1h", 0, 1), ("1h+", 1, 1e12)]})
    out["test_subsets"] = {k: {"n": int(v.sum()), "accuracy": acc(m[v]) if v.any() else None,
                               "ci95": cluster_ci(x.group.to_numpy()[v], lambda i: acc(m[v][i])) if v.sum() > 50 else None} for k, v in sub.items()}
    return out


def gain(P, s, s0):
    """Test accuracy of scores s minus that of scores s0, on the same pairs."""
    x = P[P.split == "test"]
    hit = lambda q: ((q[x.c.to_numpy()] - q[x.r.to_numpy()]) > 0).astype(float)
    d = hit(s) - hit(s0)
    return {"gain": float(d.mean()), "ci95": cluster_ci(x.group.to_numpy(), lambda i: float(d[i].mean()))}


# ---------------------------------------------------------------- HANNA

def hanna_frame():
    H = load_hanna()
    keys = open(f"{HCACHE}/keys.txt").read().split()
    H = H.set_index(H["Story ID"].astype(str)).reindex(keys).reset_index(drop=True)
    assert H["Story ID"].notna().all(), "the HANNA feature folder holds stories that are not in data/hanna/annotations.csv"
    return H


def hanna_eval(H, s):
    """How the LitBench score orders HANNA's stories: Spearman with each rated criterion. No HANNA story was trained on."""
    rows, hum, grp = [], H.is_human.to_numpy(), H.Prompt.to_numpy()
    lw = H.log_words.to_numpy()
    Z = np.column_stack([np.ones(hum.sum()), lw[hum], lw[hum] ** 2])
    for crit in HANNA_CRITERIA:
        y = H[crit].to_numpy()
        row = {"criterion": crit}
        for view, idx in {"human": np.flatnonzero(hum), "system": np.flatnonzero(~hum), "all": np.arange(len(H))}.items():
            row[view] = spearman(s[idx], y[idx])
            row[view + "_lo"], row[view + "_hi"] = cluster_ci(grp[idx], lambda i: spearman(s[idx][i], y[idx][i]))
        # within each system, then averaged: free of differences between systems
        row["system_within_source"] = float(np.mean([spearman(s[g.index], y[g.index]) for _, g in H[~H.is_human].groupby("Model")]))
        # human stories, after taking out what story length predicts of the rating
        left = y[hum] - Z @ np.linalg.lstsq(Z, y[hum], rcond=None)[0]
        row["human_beyond_length"] = spearman(s[hum], left)
        row["human_beyond_length_lo"], row["human_beyond_length_hi"] = cluster_ci(grp[hum], lambda i: spearman(s[hum][i], left[i]))
        rows.append(row)
    return rows, {"score_vs_log_words_human": spearman(s[hum], lw[hum]), "score_vs_log_words_all": spearman(s, lw)}


# ---------------------------------------------------------------- run

def main():
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log.txt", "w").close()
    P, S, info = load_pairs()
    say("pairs:", info)
    tr, va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    fire = firing(CACHE, tr_rows)
    keep = np.flatnonzero(fire >= MIN_ACTIVE)
    say(f"SAE features firing in at least {MIN_ACTIVE:.0%} of the {len(tr_rows)} training stories: {len(keep)} of {len(fire)}")
    have_hanna = os.path.exists(f"{HCACHE}/keys.txt")
    H = hanna_frame() if have_hanna else None
    res, scores, transfer, tops = {"pairs": info, "features_kept": int(len(keep))}, {"key": S.key}, [], []

    def run(name, X, lams, Xh=None, cols=None):
        t0 = time.time()
        mu, sd = standardise(X, tr_rows)
        w, lam, path = fit_path(X, tr, va, lams)
        s = X @ w.astype(np.float32)
        scores[name] = s
        r = report(P, s)
        r.update(inputs=int(X.shape[1]), lam=lam, path=path)
        if "length+sent+read" in scores and name != "length+sent+read":
            r["gain_over_length+sent+read"] = gain(P, s, scores["length+sent+read"])
        res[name] = r
        np.savez_compressed(f"{OUT}/weights_{name}.npz", w=w, mu=mu, sd=sd, keep=keep if cols is None else cols, lam=lam)
        say(f"{name:18s} inputs {X.shape[1]:6d} | lam {lam:.0e} | val {r['val']['accuracy']:.3f} | test {r['test']['accuracy']:.3f} "
            f"[{r['test']['ci95'][0]:.3f}, {r['test']['ci95'][1]:.3f}] | clean test pairs {r['test_subsets']['clean (no Reddit notes in either story)']['accuracy']:.3f} "
            f"| {time.time() - t0:.0f}s, path " + " ".join(f"{p['lam']:.0e}:{p['val_acc']:.3f}" for p in path))
        if Xh is not None:
            apply_scale(Xh, mu, sd)
            rows, extra = hanna_eval(H, Xh @ w.astype(np.float32))
            res[name]["hanna"] = extra
            transfer.extend({"model": name, **row} for row in rows)
            e = next(row for row in rows if row["criterion"] == "Engagement")
            say(f"   on HANNA, Engagement: human {e['human']:+.3f} [{e['human_lo']:+.3f}, {e['human_hi']:+.3f}] | beyond length {e['human_beyond_length']:+.3f} "
                f"| system {e['system']:+.3f} | within system {e['system_within_source']:+.3f} | all {e['all']:+.3f} | score vs length (human) {extra['score_vs_log_words_human']:+.3f}")
        return w

    small = lambda cols: np.nan_to_num(S[cols].to_numpy(np.float32))
    run("length", small(["log_words"]), [1e-6], cols=np.array(["log_words"]))
    run("length+sent+read", small(FEATURES), [1e-6], cols=np.array(FEATURES))
    surface = FEATURES + list(MARKERS)
    run("surface", small(surface), [1e-6], cols=np.array(surface))      # length, sentiment, readability and the Reddit markers
    for kind in ["dense", "mean", "mean+max", "middle"]:
        w = run("sae_" + kind if kind != "dense" else "dense", design(kind, CACHE, keep), LAMS, design(kind, HCACHE, keep) if have_hanna else None)
        if kind == "mean+max":
            for j in np.argsort(-np.abs(w))[:200]:
                tops.append({"feature": int(keep[j % len(keep)]), "pooling": "mean" if j < len(keep) else "max", "weight": float(w[j]),
                             "fires_in": float(fire[keep[j % len(keep)]])})

    pd.DataFrame(scores).to_csv(f"{OUT}/scores.csv", index=False)
    pd.DataFrame(tops).to_csv(f"{OUT}/top_features.csv", index=False)
    if transfer:
        pd.DataFrame(transfer).to_csv(f"{OUT}/hanna_transfer.csv", index=False)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
