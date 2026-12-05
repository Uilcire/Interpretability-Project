"""Independent checks of the HANNA probe: recompute test Spearman from saved predictions, and run
the full SAE-probe procedure on 10 shuffled Engagement labels. Writes results/hanna_probe_checks.json."""
import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import lasso_path

from common import SEED

p = pd.read_csv("results/hanna_engagement_test_predictions.csv")
probe = pd.read_csv("results/hanna_probe.csv")
recomputed = {
    "sae_all": float(spearmanr(p.sae_probe, p.Engagement).statistic),
    "sae_system": float(spearmanr(p.sae_probe[p.Model != "Human"], p.Engagement[p.Model != "Human"]).statistic),
    "length_all": float(spearmanr(p.length, p.Engagement).statistic),
}
reported = probe[(probe["eval"] == "test_15_prompts") & (probe.model == "sae_probe") & (probe.criterion == "Engagement")].set_index("view").spearman.to_dict()

# Shuffled labels, written independently of probe_hanna.py: same features, filter, standardisation and selection rule.
raw = pd.read_csv("data/hanna/annotations.csv")
d = raw.groupby("Story ID").agg(Engagement=("Engagement", "mean")).reset_index()
d = d.merge(pd.read_csv("splits/hanna_stories.csv")[["Story ID", "split"]], on="Story ID")
F = np.load("data/features/hanna_L12_16k.npz")
pos = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"]).loc[d["Story ID"]].to_numpy()
X = np.hstack([np.log1p(F["mean"][pos]), np.log1p(F["max"][pos])])
tr, va, te = (np.flatnonzero(d.split.to_numpy() == s) for s in ["train", "val", "test"])
keep = (X[tr].std(0) > 0) & ((X[tr] > 0).mean(0) >= 0.01)
mu, sd = X[tr][:, keep].mean(0), X[tr][:, keep].std(0)
Z = (X[:, keep] - mu) / sd


def one(seed):
    y = np.random.default_rng(seed).permutation(d.Engagement.to_numpy())
    _, coefs, _ = lasso_path(Z[tr], y[tr] - y[tr].mean(), eps=1e-2, n_alphas=25, max_iter=5000)
    pv, pt = Z[va] @ coefs, Z[te] @ coefs
    sv = [spearmanr(pv[:, j], y[va]).statistic if np.ptp(pv[:, j]) > 0 else np.nan for j in range(coefs.shape[1])]
    j = int(np.nanargmax(sv))
    return float(spearmanr(pt[:, j], y[te]).statistic) if np.ptp(pt[:, j]) > 0 else 0.0


null = Parallel(n_jobs=min(10, max(1, (os.cpu_count() or 2) - 1)))(delayed(one)(SEED + k) for k in range(10))
out = {"recomputed_test_spearman": recomputed, "reported_test_spearman": reported,
       "shuffled_label_test_spearman": {"values": null, "mean": float(np.mean(null)), "max": float(np.max(null))}}
json.dump(out, open("results/hanna_probe_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
