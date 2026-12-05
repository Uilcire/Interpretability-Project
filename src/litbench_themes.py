"""Themes: the probe's strongest features, grouped by what they fire on inside LitBench stories.

    PYTHONPATH=src .venv/bin/python src/litbench_themes.py

The ten sets of litbench_probe_groups.py were formed by statistics alone and named afterwards. Here the grouping
follows the word-level evidence instead: every feature below was read in results/litbench_features/spots.txt
(the tokens it fires on in training stories) and words.txt (the words that go with it), and features that fire
on the same kind of thing were put in one theme. Test pairs were not used to form the themes.

For each theme: the share of test pairs in which the winner has more of it, with the original text and with line
breaks removed; then a probe on the theme scores alone. A theme's score is the mean of its members' standardised
activations.

Writes results/litbench_features/themes.csv and themes.json.
"""
import json
import os

import numpy as np
import pandas as pd

from common import cluster_ci
from litbench_families import boot_means
from litbench_flat import FCACHE, inputs
from probe_litbench import CACHE, LAMS, RES, fit_path, load_pairs, standardise

OUT = f"{RES}/litbench_features"
THEMES = {   # name: (what the members fire on, feature numbers)
    "Language errors": ("grammar slips, misspellings, run-on sentences, awkward phrases",
                        [7269, 8375, 16086, 1457, 3527, 1380, 10417, 9676, 3054, 13522, 15115]),
    "Chatty, self-conscious narrator": ("casual first-person talk, a narrator commenting on their own telling", [1123, 14020]),
    "Summary-style telling": ("events reported one after another, or explained as in an essay", [7470, 14647]),
    "Dense abstract prose": ("long noun-heavy sentences with no dialogue; rare, ornate words", [2743, 7671, 3402, 5062]),
    "Paragraph breaks": ("blank lines between paragraphs and the word after one", [10957, 2423, 16286]),
    "Dialogue scenes": ("quoted speech, speech tags, questions between two characters", [14817, 12797, 11096]),
    "Concrete physical detail": ("bodies, clothes, objects, sizes", [7458, 4455]),
    "Stakes and turns": ("sacrifice and rescue; a short beat that turns the story ('And then...', 'or so I thought')", [4350, 13093]),
    "Big-picture premise": ("humanity, species and planets as the subject; science-fiction vocabulary and record formats", [7541, 14590, 11332]),
    "Notes to readers": ("'Edit:' lines, thanks for reading, links", [663, 13787, 13575, 15289]),
}


def main():
    P, S, _ = load_pairs()
    te = P[P.split == "test"]
    tgrp = te.group.to_numpy()
    res, rows, scores = {}, [], {}
    at = {k: i for i, k in enumerate(S.key)}
    fkeys = open(f"{FCACHE}/keys.txt").read().split()
    o = np.array([at[k] for k in fkeys])
    to_flat = np.full(len(S), -1)
    to_flat[o] = np.arange(len(fkeys))
    feats = np.array(sorted({f for _, fs in THEMES.values() for f in fs}))
    col = {f: i for i, f in enumerate(feats)}
    M = np.zeros((len(feats), len(THEMES)), np.float32)
    for k, (_, fs) in enumerate(THEMES.values()):
        M[[col[f] for f in fs], k] = 1 / len(fs)
    for form in ["original", "flat"]:
        if form == "original":
            Pf, rows_in, cache = P, np.arange(len(S)), CACHE
        else:                                                    # the stories of the run without line breaks
            Pf = P[(to_flat[P.c] >= 0) & (to_flat[P.r] >= 0)].copy()
            Pf["c"], Pf["r"] = to_flat[Pf.c], to_flat[Pf.r]
            rows_in, cache = np.arange(len(fkeys)), FCACHE
        tr, va = [(Pf[Pf.split == sp].c.to_numpy(), Pf[Pf.split == sp].r.to_numpy()) for sp in ["train", "val"]]
        t = Pf[Pf.split == "test"]
        tc, trj = t.c.to_numpy(), t.r.to_numpy()
        tr_rows = np.union1d(*tr)
        X = inputs("mean", cache, rows_in, feats)
        standardise(X, tr_rows)
        G = np.ascontiguousarray(X @ M)
        standardise(G, tr_rows)
        D = G[tc] - G[trj]
        more = ((D > 0) + 0.5 * (D == 0)).astype(float)
        lo, hi = boot_means(more, t.group.to_numpy())
        scores[form] = (more.mean(0), lo, hi)
        w, _, _ = fit_path(G, tr, va, LAMS)
        s = G @ w.astype(np.float32)
        h = ((s[tc] - s[trj]) > 0).astype(float)
        wx, _, _ = fit_path(X, tr, va, LAMS)
        sx = X @ wx.astype(np.float32)
        hx = ((sx[tc] - sx[trj]) > 0).astype(float)
        g = t.group.to_numpy()
        res[form] = {"train_pairs": int(len(tr[0])), "test_pairs": int(len(tc)),
                     "probe_on_theme_scores": {"accuracy": float(h.mean()), "ci95": list(cluster_ci(g, lambda i: float(h[i].mean()), n_boot=1000))},
                     f"probe_on_their_{len(feats)}_features": {"accuracy": float(hx.mean()), "ci95": list(cluster_ci(g, lambda i: float(hx[i].mean()), n_boot=1000))},
                     "theme_weights": dict(zip(THEMES, np.round(w, 3).tolist()))}
        if form == "original":
            pd.DataFrame(G, columns=list(THEMES)).assign(key=S.key.to_numpy()).to_csv(f"{OUT}/theme_scores.csv", index=False)
    for k, (name, (what, fs)) in enumerate(THEMES.items()):
        rows.append(dict(theme=name, fires_on=what, features=len(fs), members=" ".join(map(str, fs)),
                         winner_has_more=scores["original"][0][k], low=scores["original"][1][k], high=scores["original"][2][k],
                         winner_has_more_no_line_breaks=scores["flat"][0][k], low_flat=scores["flat"][1][k], high_flat=scores["flat"][2][k]))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/themes.csv", index=False)
    json.dump(res, open(f"{OUT}/themes.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print((df.drop(columns=["fires_on", "members"]).set_index("theme") * 1).round(3).to_string())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
