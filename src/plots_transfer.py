"""Is there one probe for a good plot? Probes on plot summaries of films, novels and forum stories, read across kinds.

    PYTHONPATH=src .venv/bin/python src/plots_transfer.py        # after plots_analysis.py and litbench_story_level.py summary

Three kinds of plot summary, all read by the same frozen model (layer 12; SAE features and plain activations):

  film, novel   the summaries of data/plots. Target: r, the rating minus what the controls explain (results/plots/scores.csv).
  story         the two-sentence summary of each LitBench story, written by gemma-2-2b-it. Target: which story of a
                pair got more upvotes.

Every probe is fitted the same way, so that kinds can be mixed: a score per text, trained on pairs of texts so that the
better text of a pair scores higher (fit_path of probe_litbench.py). For films and novels the pairs are drawn at random
inside a split, and the text with the higher r is the better one. Inputs are standardised inside each kind with the
mean and SD of its own training texts, and an SAE feature counts for a kind only if it fires in at least 5% of that
kind's training texts. Tests: rank correlation with r on the test films and novels; share of test pairs for stories.

  alone     a probe fitted on one kind, tested on every kind (its own kind: the reference; the others: transfer)
  pooled    one probe fitted on the training pairs of all three kinds, and one on films and novels together
  weights   how alike the weights of two probes are, and how alike their scores of the same texts are
  story     the film probe and the novel probe read on the whole story instead of its summary

Writes results/plots_transfer/: results.json, log.txt.

With the word `shared` (PYTHONPATH=src .venv/bin/python src/plots_transfer.py shared) all three kinds are put on ONE scale:
the mean and SD of all training texts together, and every feature that fires in at least 5% of the training texts of any
kind is used for every kind. The default compares each text with its own kind; this one compares raw coordinates.
Writes results_shared.json and log_shared.txt.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from common import SEED, cluster_ci, spearman
from litbench_story_level import UCACHE, Run, fires, rows_of
from plots_analysis import Boot, ci
from probe_litbench import CACHE, DATA, MIN_ACTIVE, RES, acc, fit_path, load_pairs, standardise

OUT, PCACHE = f"{RES}/plots_transfer", f"{DATA}/cache/plots"
KINDS = ["film", "novel", "story"]
LAMS = np.logspace(2, -4, 13)


SHARED = "shared" in sys.argv[1:]
TAG = "_shared" if SHARED else ""


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log{TAG}.txt", "a").write(msg + "\n")


def draw_pairs(rows, r, n, rng):
    """n random pairs of the given texts, as (better, worse) by r."""
    a, b = rng.integers(0, len(rows), 3 * n), rng.integers(0, len(rows), 3 * n)
    ok = r[a] != r[b]
    a, b = a[ok][:n], b[ok][:n]
    hi = r[a] > r[b]
    return np.where(hi, rows[a], rows[b]), np.where(hi, rows[b], rows[a])


def main():
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log{TAG}.txt", "w").close()
    rng, t_start = np.random.default_rng(SEED), time.time()

    # ---- the texts: stories first, then films, then novels, in one table of rows
    P0, S, _ = load_pairs()
    run = Run(open(f"{UCACHE}/keys.txt").read().split(), P0, S)
    SC = pd.read_csv(f"{RES}/plots/scores.csv", usecols=["key", "kind", "split", "r"], dtype={"key": str})
    meta = pd.read_csv(f"{DATA}/plots/plots_meta.csv", usecols=["key", "creator"], dtype=str).set_index("key").creator.fillna("")
    at = {k: i for i, k in enumerate(open(f"{PCACHE}/keys.txt").read().split())}
    start, D = {"story": 0}, {}
    n = run.M
    for kind in ["film", "novel"]:
        d = SC[SC.kind == kind].reset_index(drop=True)
        d["cache_row"], d["row"] = d.key.map(at).to_numpy(), n + np.arange(len(d))
        d["unit"] = d.key if kind == "film" else meta.reindex(d.key).to_numpy()
        d.loc[d.unit == "", "unit"] = d.key
        start[kind], D[kind], n = n, d, n + len(d)
    N = n
    span = {"story": slice(0, run.M), "film": slice(start["film"], start["novel"]), "novel": slice(start["novel"], N)}
    train_rows = {"story": run.tr_rows, **{k: D[k].row[D[k].split == "train"].to_numpy() for k in D}}

    # ---- pairs: the story pairs as they are; as many random pairs for films and for novels
    tr, va = {"story": run.tr}, {"story": run.va}
    for kind in D:
        d = D[kind]
        for sp, store, m in [("train", tr, len(run.tr[0])), ("val", va, len(run.va[0]))]:
            x = d[d.split == sp]
            store[kind] = draw_pairs(x.row.to_numpy(), x.r.to_numpy(), m, rng)
    test = {k: D[k][D[k].split == "test"] for k in D}
    boot = {k: Boot(test[k].unit.to_numpy()) for k in D}
    say(f"texts: {run.M:,} story summaries, {len(D['film']):,} films, {len(D['novel']):,} novels | training pairs per kind {len(run.tr[0]):,}, "
        f"validation pairs {len(run.va[0]):,} | test: {len(run.te):,} story pairs, {len(test['film']):,} films, {len(test['novel']):,} novels")

    res = {"texts": {"story": run.M, "film": len(D["film"]), "novel": len(D["novel"])}, "pairs": {"train_per_kind": len(run.tr[0]), "val_per_kind": len(run.va[0])},
           "test": {"story_pairs": len(run.te), "films": len(test["film"]), "novels": len(test["novel"])}, "inputs": {}}

    def score(s):
        """What a score per text (all rows) gets on the test texts of each kind."""
        out = {}
        for k in D:
            p, y = s[test[k].row.to_numpy()], test[k].r.to_numpy()
            out[k] = {"spearman": spearman(p, y), "ci95": ci(boot[k].values(p, y))}
        out["story"] = run.acc_m(run.margin(s[span["story"]]))
        return out

    def line(o):
        return (f"films {o['film']['spearman']:+.3f} [{o['film']['ci95'][0]:+.3f}, {o['film']['ci95'][1]:+.3f}] | "
                f"novels {o['novel']['spearman']:+.3f} [{o['novel']['ci95'][0]:+.3f}, {o['novel']['ci95'][1]:+.3f}] | "
                f"stories {o['story']['accuracy']:.3f} [{o['story']['ci95'][0]:.3f}, {o['story']['ci95'][1]:.3f}]")

    for inputs in ["sae", "dense"]:
        say(f"\n======== {inputs} inputs")
        name = "whole_mean" if inputs == "sae" else "dense"
        srcs = {"story": (np.load(f"{UCACHE}/{name}.npy", mmap_mode="r"), np.arange(run.M)),
                **{k: (np.load(f"{PCACHE}/{name}.npy", mmap_mode="r"), D[k].cache_row.to_numpy()) for k in D}}
        if inputs == "sae":
            fire = {"story": fires(UCACHE, run.tr_rows), **{k: fires(PCACHE, D[k].cache_row[D[k].split == "train"].to_numpy()) for k in D}}
            kept = {k: fire[k] >= MIN_ACTIVE for k in KINDS}
            cols = np.flatnonzero(kept["story"] | kept["film"] | kept["novel"])
            say("SAE features that fire in at least 5% of the training texts: " + ", ".join(f"{k} {int(kept[k].sum()):,}" for k in KINDS)
                + f" | in any {len(cols):,} | in all three {int((kept['story'] & kept['film'] & kept['novel']).sum()):,}")
            res["inputs"]["sae"] = {**{k: int(kept[k].sum()) for k in KINDS}, "any": int(len(cols)), "all": int((kept["story"] & kept["film"] & kept["novel"]).sum())}
        else:
            cols = None
        X = np.empty((N, srcs["story"][0].shape[1] if cols is None else len(cols)), np.float32)
        for k in KINDS:
            X[span[k]] = rows_of(srcs[k][0], srcs[k][1], cols)
            if not SHARED:
                standardise(X[span[k]], train_rows[k] - span[k].start)         # a view: the kind's rows are changed in place
                if cols is not None:
                    X[span[k]][:, ~kept[k][cols]] = 0.0                        # a feature that hardly fires in this kind says nothing there
        if SHARED:
            standardise(X, np.concatenate([train_rows[k] for k in KINDS]))     # one scale for every kind

        R, W, SCORES = {}, {}, {}

        def fit(label, kinds):
            t0 = time.time()
            c = np.concatenate([tr[k][0] for k in kinds]), np.concatenate([tr[k][1] for k in kinds])
            v = np.concatenate([va[k][0] for k in kinds]), np.concatenate([va[k][1] for k in kinds])
            w, lam, path = fit_path(X, c, v, LAMS)
            s = X @ w.astype(np.float32)
            R[label] = {"trained_on": kinds, "lam": lam, "edge": lam in (LAMS[0], LAMS[-1]), "val_accuracy": [p["val_acc"] for p in path if p["lam"] == lam][0], **score(s)}
            W[label], SCORES[label] = w, s
            say(f"{label:26s} lam {lam:.0e}{' (edge)' if R[label]['edge'] else ''} | val pairs {R[label]['val_accuracy']:.3f} | {line(R[label])} | {time.time() - t0:.0f}s")

        for k in KINDS:
            fit(f"{k} alone", [k])
        fit("film + novel", ["film", "novel"])
        fit("all three", KINDS)

        # ---- pooled against alone, on the same test texts
        cmp = {}
        for a, b, kinds in [("all three", "story alone", ["story"]), ("all three", "film alone", ["film"]), ("all three", "novel alone", ["novel"]),
                            ("film + novel", "film alone", ["film"]), ("film + novel", "novel alone", ["novel"])]:
            for k in kinds:
                if k == "story":
                    g = run.gain_m(run.margin(SCORES[a][span[k]]), run.margin(SCORES[b][span[k]]))
                    d, c95 = g["gain"], g["ci95"]
                else:
                    rows, y = test[k].row.to_numpy(), test[k].r.to_numpy()
                    d, c95 = R[a][k]["spearman"] - R[b][k]["spearman"], ci(boot[k].values(SCORES[a][rows], y) - boot[k].values(SCORES[b][rows], y))
                cmp[f"{a} minus {b}, on {k}"] = {"difference": float(d), "ci95": c95}
                say(f"   {a} minus {b}, tested on {k}: {d:+.3f} [{c95[0]:+.3f}, {c95[1]:+.3f}]")

        # ---- how alike the probes are
        alike = {}
        for a, b in [("film", "novel"), ("film", "story"), ("novel", "story")]:
            wa, wb = W[f"{a} alone"], W[f"{b} alone"]
            both = (wa != 0) & (wb != 0)
            row = {"weights_cosine": float(wa[both] @ wb[both] / np.sqrt((wa[both] @ wa[both]) * (wb[both] @ wb[both]))), "inputs_in_both": int(both.sum())}
            for k in KINDS:
                rows = np.union1d(run.te.c, run.te.r) if k == "story" else test[k].row.to_numpy()
                row[f"scores_spearman_on_test_{k}"] = spearman(SCORES[f"{a} alone"][rows], SCORES[f"{b} alone"][rows])
            alike[f"{a} and {b}"] = row
            say(f"   {a} probe and {b} probe: cosine of weights {row['weights_cosine']:+.3f} ({row['inputs_in_both']:,} inputs) | rank correlation of their scores on test "
                + ", ".join(f"{k}s {row[f'scores_spearman_on_test_{k}']:+.3f}" for k in KINDS))
        res[inputs] = {"probes": R, "pooled_minus_alone": cmp, "alike": alike}

        # ---- the film and novel probes read on the whole story (first run), standardised on the stories' own training texts
        whole = np.load(f"{CACHE}/{name}.npy", mmap_mode="r")
        Xs = rows_of(whole, run.o, cols)
        standardise(Xs, run.tr_rows)
        if cols is not None and not SHARED:
            Xs[:, ~(fires(CACHE, run.o[run.tr_rows]) >= MIN_ACTIVE)[cols]] = 0.0
        res[inputs]["read_on_the_whole_story"] = {}
        for k in ["film", "novel", "story"]:
            o = run.acc_m(run.margin(Xs @ W[f"{k} alone"].astype(np.float32)))
            res[inputs]["read_on_the_whole_story"][f"{k} alone"] = o
            say(f"   the {k}-summary probe read on the whole story: stories {o['accuracy']:.3f} [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}]")
        del X, Xs

    res["seconds"] = round(time.time() - t_start)
    json.dump(res, open(f"{OUT}/results{TAG}.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"\nwrote {OUT}/results{TAG}.json and log{TAG}.txt ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
