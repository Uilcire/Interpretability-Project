"""L1 probes on Gemma Scope SAE features (and on raw layer-12 activations) for HANNA.

Same splits and scoring as baseline_hanna.py. For the test evaluation, the L1 strength is
chosen by Spearman on the validation prompts; for cross-validation it is chosen by an inner
grouped cross-validation on each training fold. Writes results/hanna_probe.{json,csv} and
results/hanna_engagement_features.csv.
"""
import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge, lasso_path
from sklearn.model_selection import GroupKFold

from common import HANNA_CRITERIA as C, SEED, cluster_ci, load_hanna, score_hanna, spearman

FEATS = "data/features/hanna_L12_16k.npz"
N_ALPHAS, EPS, MIN_ACTIVE = 25, 1e-2, 0.01

d = load_hanna()
F = np.load(FEATS)
row = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"])
pos = row.loc[d["Story ID"]].to_numpy()
n_sae = F["mean"].shape[1]
# log1p tames the long tail of max activations (up to ~400); both poolings go in side by side.
X_SETS = {
    "sae_probe": np.hstack([np.log1p(F["mean"][pos]), np.log1p(F["max"][pos])]),
    "dense_probe": F["dense_mean"][pos].astype(np.float64),
}
X_SETS["sae_probe+length"] = np.hstack([X_SETS["sae_probe"], d[["log_words"]].to_numpy()])
NAMES = [f"mean_{i}" for i in range(n_sae)] + [f"max_{i}" for i in range(n_sae)]


def prepare(X, tr):
    """Keep columns that vary on the training rows (and, for SAE columns, fire in >=1% of them); standardise."""
    keep = X[tr].std(0) > 0
    if X.shape[1] >= 2 * n_sae:
        active = (X[tr] > 0).mean(0) >= MIN_ACTIVE
        active[2 * n_sae:] = True   # the length column, if present
        keep &= active
    mu, sd = X[tr][:, keep].mean(0), X[tr][:, keep].std(0)
    return keep, mu, sd


def path(X, y, tr, alphas=None):
    keep, mu, sd = prepare(X, tr)
    Xs = (X[tr][:, keep] - mu) / sd
    ym = y[tr].mean()
    a, coefs, _ = lasso_path(Xs, y[tr] - ym, alphas=alphas, eps=EPS, n_alphas=N_ALPHAS, max_iter=5000)
    predict = lambda idx: ((X[idx][:, keep] - mu) / sd) @ coefs + ym   # [rows, alphas]
    return a, coefs, keep, predict


def best_index(preds, y):
    s = np.array([spearman(preds[:, j], y) for j in range(preds.shape[1])])
    return int(np.nanargmax(s)), s


def fit_test(X, y, tr, va, te):
    a, coefs, keep, predict = path(X, y, tr)
    j, val_curve = best_index(predict(va), y[va])
    return predict(te)[:, j], dict(alpha=float(a[j]), nonzero=int((coefs[:, j] != 0).sum()),
                                   val_spearman=float(val_curve[j])), coefs[:, j], keep


def fit_cv(X, y, groups):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, groups=groups):
        a, _, _, predict = path(X, y, tr)
        inner = np.zeros((len(tr), len(a)))
        for itr, iva in GroupKFold(4).split(tr, groups=groups[tr]):
            inner[iva] = path(X, y, tr[itr], alphas=a)[3](tr[iva])
        j, _ = best_index(inner, y[tr])
        oof[te] = predict(te)[:, j]
    return oof


def length_pred(tr, te, y):
    m = Ridge(alpha=1.0).fit(d.iloc[tr][["log_words"]], y[tr])
    return m.predict(d.iloc[te][["log_words"]])


idx = {s: np.flatnonzero(d.split.to_numpy() == s) for s in ["train", "val", "test"]}
groups = d.Prompt.to_numpy()


def run(name, crit):
    X, y = X_SETS[name], d[crit].to_numpy()
    pred_test, info, coef, keep = fit_test(X, y, idx["train"], idx["val"], idx["test"])
    oof = fit_cv(X, y, groups)
    return name, crit, pred_test, info, coef, keep, oof


jobs = [(n, c) for n in X_SETS for c in C]
results = Parallel(n_jobs=min(len(jobs), max(1, (os.cpu_count() or 2) - 1)))(delayed(run)(n, c) for n, c in jobs)

rows, full, preds = [], {}, {}
test = d.iloc[idx["test"]]
for name, crit, pred_test, info, coef, keep, oof in results:
    preds[(name, crit)] = pred_test
    for ev, frame, pred in [("test_15_prompts", test, pred_test), ("cv_96_prompts", d, oof)]:
        s = score_hanna(frame, np.asarray(pred), crit)
        if ev == "test_15_prompts":
            s["selection"] = info
        full.setdefault(ev, {}).setdefault(name, {})[crit] = s
        for view in ["all", "system", "human"]:
            rows.append(dict(eval=ev, model=name, criterion=crit, view=view, n=s[view]["n"],
                             spearman=round(s[view]["spearman"], 3), ci_low=round(s[view]["ci95"][0], 3),
                             ci_high=round(s[view]["ci95"][1], 3)))
        rows.append(dict(eval=ev, model=name, criterion=crit, view="system_within_prompt",
                         n=int((~frame.is_human).sum()), spearman=round(s["system_within_prompt"], 3)))
    if name == "sae_probe" and crit == "Engagement":
        names = np.array(NAMES)[keep]
        nz = np.flatnonzero(coef)
        feat = pd.DataFrame({"column": names[nz], "weight": coef[nz]})
        feat["pooling"] = feat.column.str.split("_").str[0]
        feat["feature"] = feat.column.str.split("_").str[1].astype(int)
        feat = feat.reindex(feat.weight.abs().sort_values(ascending=False).index)
        feat["neuronpedia"] = [f"https://www.neuronpedia.org/gemma-2-2b/12-gemmascope-res-16k/{i}" for i in feat.feature]
        feat.drop(columns="column").to_csv("results/hanna_engagement_features.csv", index=False)

# Difference from the length baseline on the same resampled test prompts.
diffs = {}
for name in X_SETS:
    for crit in C:
        y = test[crit].to_numpy()
        lp, pp = length_pred(idx["train"], idx["test"], d[crit].to_numpy()), preds[(name, crit)]
        hm = ~test.is_human.to_numpy()
        diffs.setdefault(name, {})[crit] = {}
        for view, m in [("all", np.ones(len(y), bool)), ("system", hm)]:
            g, yy, a, b = test.Prompt.to_numpy()[m], y[m], pp[m], lp[m]
            stat = lambda i: spearman(a[i], yy[i]) - spearman(b[i], yy[i])
            diffs[name][crit][view] = {"diff": stat(np.arange(len(yy))), "ci95": cluster_ci(g, stat)}

# Shuffled-label check: an SAE probe trained on permuted Engagement should score about 0.
rng = np.random.default_rng(SEED)
y_perm = rng.permutation(d.Engagement.to_numpy())
null = spearman(fit_test(X_SETS["sae_probe"], y_perm, idx["train"], idx["val"], idx["test"])[0], y_perm[idx["test"]])

pd.DataFrame(rows).to_csv("results/hanna_probe.csv", index=False)
pd.DataFrame({"Story ID": test["Story ID"].to_numpy(), "Model": test.Model.to_numpy(), "Engagement": test.Engagement.to_numpy(),
              "sae_probe": preds[("sae_probe", "Engagement")], "length": length_pred(idx["train"], idx["test"], d.Engagement.to_numpy())}
             ).to_csv("results/hanna_engagement_test_predictions.csv", index=False)
json.dump({"settings": {"features": FEATS, "n_alphas": N_ALPHAS, "eps": EPS, "min_active_share": MIN_ACTIVE, "seed": SEED},
           "shuffled_label_test_spearman": null, "diff_vs_length_test": diffs, "scores": full},
          open("results/hanna_probe.json", "w"), indent=1)

t = pd.DataFrame(rows)
for ev in ["test_15_prompts", "cv_96_prompts"]:
    for view in ["all", "system", "human"]:
        print(ev, view)
        print(t[(t["eval"] == ev) & (t["view"] == view)].pivot(index="model", columns="criterion", values="spearman")[C].to_string())
print("selection (test eval):", {f"{k[0]}/{k[1]}": full["test_15_prompts"][k[0]][k[1]]["selection"] for k in [("sae_probe", "Engagement"), ("dense_probe", "Engagement")]})
print("Engagement diff vs length:", json.dumps({n: diffs[n]["Engagement"] for n in diffs}, indent=1))
print("shuffled-label check:", round(null, 3))
