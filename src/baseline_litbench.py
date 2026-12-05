"""Held-out LitBench baselines. Writes results/litbench_baselines.json."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import FEATURES, SEED, cluster_ci, text_features

raw = pd.read_parquet("data/litbench/train.parquet")
sp = pd.read_csv("splits/litbench_pairs.csv")
d = raw.iloc[sp.row.to_numpy()].reset_index(drop=True)
d["group"], d["split"] = sp.group.values, sp.split.values
f = text_features(pd.concat([d.chosen_story, d.rejected_story]), "data/litbench/features.parquet")
for k in FEATURES + ["words"]:
    d["c_" + k] = d.chosen_story.map(f[k]).astype(float)
    d["r_" + k] = d.rejected_story.map(f[k]).astype(float)
d["gap_h"] = (d.chosen_timestamp - d.rejected_timestamp).dt.total_seconds() / 3600
tr, va, te = (d[d.split == s].reset_index(drop=True) for s in ["train", "val", "test"])


def deltas(x, cols):
    return x[["c_" + c for c in cols]].to_numpy() - x[["r_" + c for c in cols]].to_numpy()


def acc(margin):
    """Fraction correct, counting an exact tie as half."""
    return float(((margin > 0) + 0.5 * (margin == 0)).mean())


def fit(cols):
    X = deltas(tr, cols)
    # Scale without centering: subtracting a mean would act like an intercept.
    sc = StandardScaler(with_mean=False).fit(X)
    flip = np.random.default_rng(SEED).random(len(X)) < 0.5
    Xf = np.where(flip[:, None], -X, X)
    m = LogisticRegression(fit_intercept=False, C=1.0, max_iter=2000).fit(sc.transform(Xf), (~flip).astype(int))
    return lambda x: sc.transform(deltas(x, cols)) @ m.coef_[0], m.coef_[0].tolist()


out = {"pairs": {"train": len(tr), "val": len(va), "test": len(te)}}
for name, cols in {"length": ["log_words"], "length+sent+read": FEATURES}.items():
    score, coef = fit(cols)
    res = {"coef_standardized": dict(zip(cols, coef))}
    for split, x in [("val", va), ("test", te)]:
        mg = score(x)
        res[split] = {"accuracy": acc(mg), "ci95_by_prompt": cluster_ci(x.group, lambda i: acc(mg[i]))}
    mg = score(te)
    ad = (te.c_words - te.r_words).abs()
    res["test_by_length_gap"] = {lab: {"n": int(((ad >= a) & (ad < b)).sum()), "accuracy": acc(mg[(ad >= a) & (ad < b)])} for lab, a, b in [("<100", 0, 100), ("100-300", 100, 300), ("300-600", 300, 600), ("600+", 600, 1e9)]}
    res["test_by_time_gap"] = {lab: {"n": int(((te.gap_h >= a) & (te.gap_h < b)).sum()), "accuracy": acc(mg[(te.gap_h >= a) & (te.gap_h < b)])} for lab, a, b in [("<1h", 0, 1), ("1-6h", 1, 6), ("6h+", 6, 1e12)]}
    out[name] = res

# Fixed rule and sanity checks
md = te.c_words - te.r_words
out["longer_wins_rule_test"] = {"accuracy": acc(md.to_numpy()), "ci95_by_prompt": cluster_ci(te.group, lambda i: acc(md.to_numpy()[i]))}
out["longer_wins_rule_all_train"] = acc((tr.c_words - tr.r_words).to_numpy())
g = np.random.default_rng(SEED)
sign = g.choice([-1, 1], len(te))
out["coin_flip_labels_check"] = acc(sign * fit(FEATURES)[0](te))
out["posted_later_rule_note"] = "Not a usable baseline: LitBench selects only pairs where the winner is later, so it would score 100%."
raw_d = (raw.chosen_story.str.split().str.len() - raw.rejected_story.str.split().str.len()).to_numpy()
out["position_slices_longer_rule"] = {f"rows {a}-{a+50}": acc(raw_d[a:a + 50]) for a in [500, 2500, 5000, 10000, 20000, 30000]}
json.dump(out, open("results/litbench_baselines.json", "w"), indent=1)
print(json.dumps(out, indent=1))
