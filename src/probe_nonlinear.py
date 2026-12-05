"""Does a nonlinear probe predict HANNA Engagement better than a linear one?

A linear probe adds up independent pushes from each feature. A nonlinear probe can also use
combinations ("dialogue helps only in a coherent story"). If it predicts clearly better, part of
the signal lies in such combinations; if not, combinations don't explain the remaining gap, at
least at HANNA's size (about 840 training stories per fold, about 77 of them human).

Two inputs, both from layer 12:
  dense  the whole-story mean of the raw residual stream (2,304 numbers)
  sae    log1p of mean- and max-pooled SAE features, keeping those that fire in at least 5% of
         the training stories in each fold (stricter than the Lasso's 1%, so rare features like
         the start-of-document detector can't dominate)

Three probes on each:
  linear  ridge regression
  rbf     kernel ridge with an RBF kernel: a smooth nonlinear function of the features, the
          natural nonlinear extension of ridge for small data
  mlp     a small neural network (one hidden layer of 128 ReLU units, L2 weight decay), averaged
          over 3 random starts

All settings are chosen inside each training fold (inner 4-fold, grouped by prompt), and scores
are 5-fold cross-validation grouped by prompt over all 96 prompts, as in probe_layers.py. The test
set is not used. "Gain" is a probe minus the linear probe on the same input, with intervals from
resampling prompts. Writes results/hanna_nonlinear.csv and results/hanna_nonlinear_oof.csv.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor

from common import cluster_ci, load_hanna, ridge_all, spearman

MIN_ACTIVE = 0.05
RBF_SCALES = [0.1, 0.3, 1.0, 3.0]        # gamma = scale / median squared distance
MLP_ALPHAS = [1.0, 10.0, 100.0]          # L2 weight decay
MLP_SEEDS = 3


def prep(X, tr, sae):
    """Columns to keep and the standardised matrix, using training rows only."""
    keep = X[tr].std(0) > 0
    if sae:
        keep &= (X[tr] > 0).mean(0) >= MIN_ACTIVE
    Xk = X[:, keep]
    mu, sd = Xk[tr].mean(0), Xk[tr].std(0)
    return (Xk - mu) / sd


def sq_dists(Xs):
    n2 = (Xs ** 2).sum(1)
    return np.maximum(n2[:, None] + n2[None, :] - 2 * Xs @ Xs.T, 0)


def best_by_inner(y, tr, groups, predict_inner, settings):
    """Pick the setting whose inner-CV predictions on `tr` have the highest Spearman."""
    scores = []
    for s in settings:
        inner = np.zeros(len(tr))
        for itr, iva in GroupKFold(4).split(tr, groups=groups[tr]):
            inner[iva] = predict_inner(s, tr[itr], tr[iva])
        scores.append(spearman(inner, y[tr]))
    return settings[int(np.nanargmax(scores))], scores


def kernel_probe(K_of, y, tr, te, groups, settings):
    """Kernel ridge where `K_of(setting)` gives the kernel and each setting also scans all ridge strengths."""
    cands = []
    for s in settings:
        K = K_of(s)
        pred_te, alphas = ridge_all(K, y, tr, te)
        inner = np.zeros((len(tr), len(alphas)))
        for itr, iva in GroupKFold(4).split(tr, groups=groups[tr]):
            inner[iva] = ridge_all(K, y, tr[itr], tr[iva], alphas)[0]
        sc = np.array([spearman(inner[:, j], y[tr]) for j in range(len(alphas))])
        j = int(np.nanargmax(sc))
        cands.append((sc[j], pred_te[:, j], (s, j in (0, len(alphas) - 1))))
    best = max(cands, key=lambda c: c[0])
    return best[1], best[2]


def mlp_predict(Xs, y, fit_rows, pred_rows, alpha):
    ym, ys = y[fit_rows].mean(), y[fit_rows].std()
    out = np.zeros(len(pred_rows))
    for seed in range(MLP_SEEDS):
        m = MLPRegressor(hidden_layer_sizes=(128,), alpha=alpha, learning_rate_init=1e-3, max_iter=300,
                         random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m.fit(Xs[fit_rows], (y[fit_rows] - ym) / ys)
        out += m.predict(Xs[pred_rows])
    return out / MLP_SEEDS * ys + ym


def cv_all(X, y, groups, sae, models=("linear", "rbf", "mlp"), log=print):
    """Out-of-fold predictions for each probe, plus the settings chosen in each fold."""
    oof = {m: np.zeros(len(y)) for m in models}
    chosen = {m: [] for m in models}
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, groups=groups)):
        t0 = time.time()
        Xs = prep(X, tr, sae)
        if "linear" in models:
            p, info = kernel_probe(lambda s: Xs @ Xs.T, y, tr, te, groups, [None])
            oof["linear"][te] = p; chosen["linear"].append(info)
        if "rbf" in models:
            D = sq_dists(Xs)
            med = np.median(D[np.ix_(tr, tr)][np.triu_indices(len(tr), 1)])
            p, info = kernel_probe(lambda s: np.exp(-s * D / med), y, tr, te, groups, RBF_SCALES)
            oof["rbf"][te] = p; chosen["rbf"].append(info)
        if "mlp" in models:
            a, _ = best_by_inner(y, tr, groups, lambda a, f, v: mlp_predict(Xs, y, f, v, a), MLP_ALPHAS)
            oof["mlp"][te] = mlp_predict(Xs, y, tr, te, a); chosen["mlp"].append(a)
        log(f"  fold {k + 1}/5: {Xs.shape[1]} columns, {time.time() - t0:.0f}s")
    return oof, chosen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--criterion", default="Engagement")
    args = ap.parse_args()

    d = load_hanna()
    F = np.load("data/features/hanna_L12_16k.npz")
    pos = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"]).loc[d["Story ID"]].to_numpy()
    INPUTS = {"dense": (F["dense_mean"][pos].astype(np.float64), False),
              "sae": (np.hstack([np.log1p(F["mean"][pos]), np.log1p(F["max"][pos])]).astype(np.float64), True)}
    y, groups = d[args.criterion].to_numpy(), d.Prompt.to_numpy()
    human = d.is_human.to_numpy()
    VIEWS = {"all": np.arange(len(d)), "system": np.flatnonzero(~human), "human": np.flatnonzero(human)}

    rows, oof_all = [], {}
    for name, (X, sae) in INPUTS.items():
        print(f"{name} input:", flush=True)
        oof, chosen = cv_all(X, y, groups, sae, log=lambda s: print(s, flush=True))
        print("  chosen settings per fold:", chosen, flush=True)
        for m, p in oof.items():
            oof_all[f"{name}_{m}"] = p
            for view, idx in VIEWS.items():
                g, yy, pp, lp = groups[idx], y[idx], p[idx], oof["linear"][idx]
                ci = cluster_ci(g, lambda i: spearman(pp[i], yy[i]))
                gain = spearman(pp, yy) - spearman(lp, yy)
                gci = cluster_ci(g, lambda i: spearman(pp[i], yy[i]) - spearman(lp[i], yy[i])) if m != "linear" else [0.0, 0.0]
                rows.append(dict(criterion=args.criterion, input=name, probe=m, view=view, n=len(idx),
                                 spearman=round(spearman(pp, yy), 3), ci_low=round(ci[0], 3), ci_high=round(ci[1], 3),
                                 gain_vs_linear=round(gain, 3), gain_low=round(gci[0], 3), gain_high=round(gci[1], 3)))
    t = pd.DataFrame(rows)
    t.to_csv("results/hanna_nonlinear.csv", index=False)
    pd.DataFrame({"Story ID": d["Story ID"], "Model": d.Model, args.criterion: y, **oof_all}).to_csv(
        "results/hanna_nonlinear_oof.csv", index=False)
    with pd.option_context("display.width", 200):
        print(t.to_string(index=False))
