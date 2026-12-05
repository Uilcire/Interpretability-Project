"""The ten sets of the probe's strongest features, with and without line breaks.

    PYTHONPATH=src .venv/bin/python src/litbench_flat_groups.py      # after litbench_flat.py and litbench_probe_groups.py

For the stories of the run without line breaks ("flat"), it takes the 100 strongest features of the first probe and
their ten sets (results/litbench_families/probe_groups.csv) and compares the two text forms on the same pairs:

  - how often each set's features fire, and how strongly, in the original and in the flat text
  - the share of test pairs in which the winner has more of each set
  - a probe on the ten set scores, and a probe on the 100 features, fitted and tested within each text form
  - how many of the flat probe's own 100 strongest features are among the first probe's 100

Writes results/litbench_flat/groups.csv and groups.json.
"""
import json

import numpy as np
import pandas as pd

from common import cluster_ci
from litbench_families import boot_means
from litbench_flat import FCACHE, OUT, inputs
from probe_litbench import CACHE, LAMS, RES, fit_path, load_pairs, standardise

FAM = f"{RES}/litbench_families"


def main():
    P, S, _ = load_pairs()
    at = {k: i for i, k in enumerate(S.key)}
    fkeys = open(f"{FCACHE}/keys.txt").read().split()
    o, M = np.array([at[k] for k in fkeys]), len(fkeys)
    to_flat = np.full(len(S), -1)
    to_flat[o] = np.arange(M)
    P = P[(to_flat[P.c] >= 0) & (to_flat[P.r] >= 0)].reset_index(drop=True)
    P["c"], P["r"] = to_flat[P.c], to_flat[P.r]
    tr, va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
    te = P[P.split == "test"]
    tc, trj, tgrp = te.c.to_numpy(), te.r.to_numpy(), te.group.to_numpy()
    tr_rows = np.union1d(*tr)
    mem = pd.read_csv(f"{FAM}/probe_group_members.csv")
    names = json.load(open(f"{FAM}/probe_group_names.json"))
    feats, lab, K = mem.feature.to_numpy(), mem.group.to_numpy(), mem.group.max() + 1
    onehot = np.zeros((len(feats), K), np.float32)
    onehot[np.arange(len(feats)), lab] = 1
    onehot /= onehot.sum(0)
    hit = lambda s: ((s[tc] - s[trj]) > 0).astype(float) + 0.5 * ((s[tc] - s[trj]) == 0)
    ci = lambda h: cluster_ci(tgrp, lambda i: float(h[i].mean()), n_boot=1000)

    def probe(X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        w, _, _ = fit_path(X, tr, va, LAMS)
        return hit(X @ w.astype(np.float32))

    shift = pd.read_csv(f"{OUT}/feature_shift.csv").set_index("feature")
    res, cols, hits = {}, {}, {}
    for form, (cache, rows) in {"original": (CACHE, o), "flat": (FCACHE, np.arange(M))}.items():
        X = inputs("mean", cache, rows, feats)
        standardise(X, tr_rows)
        G = np.ascontiguousarray(X @ onehot)
        standardise(G, tr_rows)
        D = G[tc] - G[trj]
        more = ((D > 0) + 0.5 * (D == 0)).astype(float)
        lo, hi = boot_means(more, tgrp)
        cols[f"winner_has_more_{form}"], cols[f"low_{form}"], cols[f"high_{form}"] = more.mean(0), lo, hi
        cols[f"fires_in_{form}"] = [float(shift[f"fires_in_{form}"].reindex(feats[lab == k]).mean()) for k in range(K)]
        cols[f"mean_activation_{form}"] = [float(shift[f"mean_activation_{form}"].reindex(feats[lab == k]).mean()) for k in range(K)]
        hits[form] = {"ten set scores": probe(G), "the 100 features": probe(X)}
        res[form] = {k: {"test_accuracy": float(h.mean()), "ci95": list(ci(h))} for k, h in hits[form].items()}
    res["flat_minus_original"] = {}
    for k in hits["flat"]:
        d = hits["flat"][k] - hits["original"][k]
        res["flat_minus_original"][k] = {"gain": float(d.mean()), "ci95": list(ci(d))}
    top = lambda form: set(shift[f"weight_{form}"].abs().sort_values(ascending=False).index[:100])
    res["flat probe's 100 strongest features that are also among the original probe's 100 (same pairs)"] = len(top("flat") & top("original"))
    res["flat probe's 100 strongest features that are among the 100 grouped here"] = len(top("flat") & set(feats.tolist()))
    g = pd.DataFrame(dict(group=range(K), name=[names[str(k)]["short"] for k in range(K)], features=[int((lab == k).sum()) for k in range(K)], **cols))
    g.to_csv(f"{OUT}/groups.csv", index=False)
    json.dump(res, open(f"{OUT}/groups.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(g[["name", "features", "fires_in_original", "fires_in_flat", "mean_activation_original", "mean_activation_flat", "winner_has_more_original", "winner_has_more_flat"]].round(3).to_string(index=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
