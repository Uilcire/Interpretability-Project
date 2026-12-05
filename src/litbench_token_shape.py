"""A story as a path instead of a point: shape measures from the per-token data of the test stories.

    PYTHONPATH=src .venv/bin/python src/litbench_token_shape.py        # about a minute; writes results/litbench_token_shape/

The probes average over the tokens of a story, which hides where things happen. The word-by-word run saved, for every
token of the 5,248 test stories, the dense probe's score of that token and its 8 strongest SAE features. Each story of
200 tokens or more is cut into 20 equal windows, which gives two paths:

  score path          the mean token score of each window: how the probe's liking of the text moves through the story
  contribution path   each window as a vector over SAE features, built from what the run saved for each token: the 8
                      features that push the probe's score most there, with their positive pushes. This is NOT a path
                      through the story's content: the features are chosen by the probe's weights, not by how active
                      they are, and only 8 per token are kept. It cannot stand in for the embedding paths of the
                      story-shape literature; those need per-sentence activations from a new pass of the model.

Measures. "Order-free" ones do not change if the windows are put in another order; the others do.

  score path     unevenness (SD over windows; order-free), turns (changes of direction of the smoothed path),
                 swing (mean size of a move between two turns), smoothness (correlation of neighbouring windows).
                 For the last three, also z: the value against 200 random orders of the story's own windows.
  contribution path  spread (mean distance between any two windows; order-free), step (mean distance between neighbouring
                 windows), order ratio (step / spread; the expected value for a random order is 1), novelty (mean
                 distance of a window from the average of all earlier windows) and its late-minus-early change,
                 return (similarity of the last three windows to the first three, over the story's mean similarity).

Tests, on the test pairs whose two stories are long enough: in what share of pairs the winner has the higher value; and
whether the measure still goes with winning once the probe's score and the length of the two stories are held fixed
(a logistic model on the differences within a pair; the coefficient is per standard deviation of the measure).

Also: the probe read only at certain tokens (sentence ends, paragraph breaks) against the same number of random tokens.
This reuses the probe that was trained on whole-story means; a probe trained on those tokens alone might find more.

There is no training set with per-token data, so nothing is fitted to these measures except the three-number model above.
That model is fitted on the test pairs themselves, and about twenty measures are looked at, so a starred line is a
lead to follow up, not a tested result.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

from common import SEED
from litbench_families import boot_means
from litbench_tokens import kind_of, read_tokens, test_pairs

RES = os.environ.get("CS230_RESULTS", "results")
OUT = f"{RES}/litbench_token_shape"
W, MIN_TOKENS, N_PERM, N_BOOT, N_FEATURES = 20, 200, 200, 400, 16384


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def smooth3(c):
    p = np.pad(c, ((0, 0), (1, 1)), mode="edge")
    return (p[:, :-2] + p[:, 1:-1] + p[:, 2:]) / 3


def path_measures(c):
    """turns, swing and smoothness of each row of c (stories by windows)."""
    s = smooth3(c)
    d = np.sign(np.diff(s, axis=1))
    turn = (d[:, 1:] * d[:, :-1]) < 0                              # a change of direction between two steps
    turns = turn.sum(1).astype(float)
    swing = np.empty(len(c))
    for i in range(len(c)):
        ext = np.concatenate([[0], np.flatnonzero(turn[i]) + 1, [c.shape[1] - 1]])
        swing[i] = np.abs(np.diff(s[i, ext])).mean()
    a, b = c[:, :-1] - c[:, :-1].mean(1, keepdims=True), c[:, 1:] - c[:, 1:].mean(1, keepdims=True)
    smooth = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    return {"turns": turns, "swing": swing, "smoothness": smooth}


def pair_model(X, grp, rng):
    """P(winner) = sigmoid(X b) on within-pair differences X (winner minus loser). Coefficients with intervals over prompts."""
    def fit(Z):
        f = lambda b: (np.logaddexp(0, -Z @ b).mean() + 1e-4 * b @ b, -(Z * (1 / (1 + np.exp(Z @ b)))[:, None]).mean(0) + 2e-4 * b)
        return minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    b = fit(X)
    _, inv = np.unique(grp, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    B = np.array([fit(X[np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])]) for _ in range(N_BOOT)])
    return b, np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)


def main():
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log.txt", "w").close()
    rng = np.random.default_rng(SEED)
    T = read_tokens(with_words=True)
    c_, r_, grp_ = test_pairs(T["keys"])
    n, ptr, S = T["n"], T["ptr"], len(T["n"])
    long = n >= MIN_TOKENS
    say(f"{S:,} test stories, {ptr[-1]:,} tokens | stories of {MIN_TOKENS} tokens or more: {int(long.sum()):,} | windows per story: {W}")

    # ---- the two paths
    win = np.minimum((T["pos"] * W) // n[T["story"]], W - 1)       # the window of each token
    cell = T["story"] * W + win
    cnt = np.bincount(cell, minlength=S * W).astype(float)
    curve = {k: (np.bincount(cell, T[k], S * W) / np.maximum(cnt, 1)).reshape(S, W) for k in ["dense", "sae"]}
    rows = np.repeat(cell, T["top_idx"].shape[1])
    V = sparse.csr_matrix((np.maximum(T["top_val"].ravel(), 0).astype(np.float64), (rows, T["top_idx"].ravel().astype(np.int64))), shape=(S * W, N_FEATURES))
    V = sparse.diags(1 / np.maximum(np.sqrt(np.asarray(V.multiply(V).sum(1)).ravel()), 1e-9)) @ V
    story_score = {k: np.add.reduceat(T[k], ptr[:-1]) / n for k in ["dense", "sae"]}

    M = {}
    for k in ["dense", "sae"]:
        c = curve[k]
        tag = "score path" if k == "dense" else "score path (SAE pushes)"
        M[f"{tag}: unevenness"] = c.std(1)
        obs = path_measures(c)
        perm = {m: np.empty((N_PERM, S)) for m in obs}
        for p in range(N_PERM):
            o = path_measures(np.take_along_axis(c, np.argsort(rng.random(c.shape), axis=1), axis=1))
            for m in o:
                perm[m][p] = o[m]
        for m in obs:
            M[f"{tag}: {m}"] = obs[m]
            M[f"{tag}: {m}, z against random orders"] = (obs[m] - perm[m].mean(0)) / (perm[m].std(0) + 1e-9)

    off, iu = ~np.eye(W, dtype=bool), np.triu_indices(W, 1)
    fp = {k: np.full(S, np.nan) for k in ["spread", "step", "order ratio", "novelty", "novelty, late minus early", "return"]}
    for i in np.flatnonzero(long):
        v = V[i * W:(i + 1) * W]
        G = (v @ v.T).toarray()
        D = 1 - G
        fp["spread"][i], fp["step"][i] = D[iu].mean(), np.diagonal(D, 1).mean()
        fp["order ratio"][i] = fp["step"][i] / fp["spread"][i]
        dense = v.toarray()
        cum = np.cumsum(dense, 0)[:-1]                              # the sum of all earlier windows, for windows 1..W-1
        nov = 1 - (dense[1:] * cum).sum(1) / np.maximum(np.linalg.norm(cum, axis=1), 1e-9)
        fp["novelty"][i], fp["novelty, late minus early"][i] = nov.mean(), nov[W // 2:].mean() - nov[:W // 2].mean()
        fp["return"][i] = G[:3, -3:].mean() / G[off].mean()
    M.update({f"contribution path: {k}": v for k, v in fp.items()})

    # ---- winner against loser
    ok = long[c_] & long[r_]
    c, r, grp = c_[ok], r_[ok], grp_[ok]
    say(f"test pairs with both stories long enough: {len(c):,} of {len(c_):,}")
    ln = np.log(n.astype(float))
    base = np.column_stack([story_score["dense"][c] - story_score["dense"][r], ln[c] - ln[r]])
    base /= base.std(0)
    res, rows_out = {"pairs": int(len(c)), "stories_long_enough": int(long.sum()), "windows": W, "measures": {}}, []
    say(f"\n{'measure':58s} {'winner higher':>22s}   {'with score and length fixed (per SD)':>38s}   corr. with length")
    for name, v in M.items():
        d = v[c] - v[r]
        w = ((d > 0) + 0.5 * (d == 0))[:, None]
        lo, hi = boot_means(w, grp)
        b, blo, bhi = pair_model(np.column_stack([base, d / d.std()]), grp, rng)
        rl = float(np.corrcoef(v[long], ln[long])[0, 1])
        res["measures"][name] = {"winner_higher": float(w.mean()), "ci95": [float(lo[0]), float(hi[0])], "coef_per_sd_controlled": float(b[2]),
                                 "coef_ci95": [float(blo[2]), float(bhi[2])], "corr_with_log_tokens": rl, "mean": float(np.nanmean(v[long]))}
        rows_out.append({"measure": name, "winner_higher_%": 100 * w.mean(), "lo": 100 * lo[0], "hi": 100 * hi[0], "coef": b[2], "coef_lo": blo[2], "coef_hi": bhi[2], "corr_len": rl})
        star = "*" if (blo[2] > 0 or bhi[2] < 0) else " "
        say(f"{name:58s} {100 * w.mean():5.1f}% [{100 * lo[0]:.1f}, {100 * hi[0]:.1f}]   {b[2]:+.3f} [{blo[2]:+.3f}, {bhi[2]:+.3f}] {star}   {rl:+.2f}")
    b, blo, bhi = pair_model(base, grp, rng)
    res["base_model"] = {"probe_score_coef": float(b[0]), "length_coef": float(b[1])}
    say(f"(the two fixed inputs alone: probe score {b[0]:+.3f} [{blo[0]:+.3f}, {bhi[0]:+.3f}], log length {b[1]:+.3f} [{blo[1]:+.3f}, {bhi[1]:+.3f}])")
    say(f"mean order ratio of a story: {np.nanmean(fp['order ratio']):.3f} (1 = neighbouring windows no more alike than any two windows)")
    pd.DataFrame(rows_out).to_csv(f"{OUT}/measures.csv", index=False, float_format="%.4g")

    # ---- the probe read at some tokens only (all test pairs)
    kinds = np.array([kind_of(w) for w in T["words"]], dtype=object)
    sets = {"sentence ends (. ! ?)": kinds == "sentence end (. ! ?)", "paragraph and line breaks": np.isin(kinds, ["paragraph break", "single line break"])}
    sets["sentence ends and breaks"] = sets["sentence ends (. ! ?)"] | sets["paragraph and line breaks"]
    say(f"\n{'the dense probe read at':34s} {'share of tokens':>16s} {'test pairs':>11s} {'accuracy':>22s}   {'same number of random tokens':>30s}")
    res["read_at"] = {}
    full = story_score["dense"]
    for name, mask in {"all tokens": np.ones(len(kinds), bool), **sets}.items():
        k = np.add.reduceat(mask.astype(float), ptr[:-1])
        s = np.add.reduceat(np.where(mask, T["dense"], 0.0), ptr[:-1]) / np.maximum(k, 1)
        okp = (k[c_] > 0) & (k[r_] > 0)
        d = (s[c_] - s[r_])[okp]
        w = ((d > 0) + 0.5 * (d == 0))[:, None]
        lo, hi = boot_means(w, grp_[okp])
        row = {"share_of_tokens": float(mask.mean()), "pairs": int(okp.sum()), "accuracy": float(w.mean()), "ci95": [float(lo[0]), float(hi[0])]}
        line = f"{name:34s} {mask.mean():15.1%} {int(okp.sum()):11,d} {100 * w.mean():6.1f}% [{100 * lo[0]:.1f}, {100 * hi[0]:.1f}]"
        if name != "all tokens":
            accs = []
            for _ in range(20):                                      # as many random tokens per story as the set has there
                u = rng.random(len(kinds))
                order = np.lexsort((u, T["story"]))
                rank = np.empty(len(kinds), np.int64)
                rank[order] = np.arange(len(kinds)) - ptr[T["story"][order]]
                pick = rank < k[T["story"]]
                sr = np.add.reduceat(np.where(pick, T["dense"], 0.0), ptr[:-1]) / np.maximum(k, 1)
                dr = (sr[c_] - sr[r_])[okp]
                accs.append(float(((dr > 0) + 0.5 * (dr == 0)).mean()))
            row["random_tokens_accuracy_mean"], row["random_tokens_accuracy_range"] = float(np.mean(accs)), [float(min(accs)), float(max(accs))]
            line += f"   {100 * np.mean(accs):5.1f}% ({100 * min(accs):.1f} to {100 * max(accs):.1f})"
        res["read_at"][name] = row
        say(line)
    del full

    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
    say(f"\nwrote {OUT}/results.json, measures.csv and log.txt")


if __name__ == "__main__":
    main()
