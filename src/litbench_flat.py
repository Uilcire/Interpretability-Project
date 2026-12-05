"""Does the LitBench probe still work when the model cannot see line breaks?

    PYTHONPATH=src .venv/bin/python src/litbench_cache.py litbench_flat    # once, after the download
    PYTHONPATH=src .venv/bin/python src/litbench_flat.py                   # add the word "parts" for each fifth alone

notebooks/litbench_flat_colab.ipynb read LitBench stories again with every run of line breaks, tabs and spaces
replaced by one space ("flat" text). A story has the same key in both runs. This script keeps the pairs whose
two stories are in the flat run and fits the probes of probe_litbench.py twice on exactly those pairs, in the
same way: once on the first run's features ("original") and once on the flat run's ("flat").

It reports
  - a check that the two runs agree on the stories that had no line breaks to begin with,
  - the test accuracy of each probe, and flat minus original on the same test pairs,
  - each probe read on the other text form (weights fitted on one form, features from the other),
  - the flat probe against the word-count and layout baselines of baseline_litbench_text.py,
  - how each probe's score orders HANNA's stories (HANNA's texts have no line breaks),
  - how often each SAE feature fires in the two text forms (feature_shift.csv),
  - with "parts": the probe on each fifth of the story alone, for both text forms.

Writes results/litbench_flat/: results.json, log.txt, scores.csv, weights_<model>.npz, feature_shift.csv and
hanna_transfer.csv.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from common import cluster_ci
from litbench_features import story_key
from probe_litbench import (CACHE, DATA, HCACHE, LAMS, MIN_ACTIVE, RES, acc, apply_scale, design, firing, fit_path, gain,
                            hanna_eval, hanna_frame, load_pairs, report, standardise)

FCACHE, OUT = f"{DATA}/cache/litbench_flat", f"{RES}/litbench_flat"
flatten = lambda t: " ".join(t.split())                    # the same line as in the notebook


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def inputs(kind, cache, rows, keep, block=2048):
    """Inputs for the given stories (row numbers in a cache folder). kind: dense, mean, or part1 ... part5."""
    name = "dense" if kind == "dense" else "whole_mean" if kind == "mean" else "slice_mean"
    arr = np.load(f"{cache}/{name}.npy", mmap_mode="r")
    cols = np.arange(arr.shape[-1]) if kind == "dense" else keep
    out = np.empty((len(rows), len(cols)), np.float32)
    for i in range(0, len(rows), block):
        b = arr[rows[i:i + block], int(kind[4:]) - 1] if kind.startswith("part") else arr[rows[i:i + block]]
        out[i:i + block] = b[:, cols]
    return out


def usage(cache, rows, block=2048):
    """For every SAE feature: the share of the given stories it fires in, and its mean activation over them."""
    wx, wm = np.load(f"{cache}/whole_max.npy", mmap_mode="r"), np.load(f"{cache}/whole_mean.npy", mmap_mode="r")
    n, s = np.zeros(wx.shape[1]), np.zeros(wx.shape[1])
    for i in range(0, len(rows), block):
        n += (wx[rows[i:i + block]] > 0).sum(0)
        s += np.expm1(wm[rows[i:i + block]].astype(np.float64)).sum(0)
    return n / len(rows), s / len(rows)


def main(which):
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log.txt", "w").close()
    assert os.path.exists(f"{FCACHE}/keys.txt"), f"{FCACHE} is missing: run src/litbench_cache.py litbench_flat first"
    P, S, info = load_pairs()
    at = {k: i for i, k in enumerate(S.key)}
    fkeys = open(f"{FCACHE}/keys.txt").read().split()
    assert all(k in at for k in fkeys), "the flat run holds stories that the first run does not"
    o, M = np.array([at[k] for k in fkeys]), len(fkeys)        # flat row j is row o[j] of the first run
    to_flat = np.full(len(S), -1)
    to_flat[o] = np.arange(M)
    P = P[(to_flat[P.c] >= 0) & (to_flat[P.r] >= 0)].reset_index(drop=True)
    P["c"], P["r"] = to_flat[P.c], to_flat[P.r]                # from here on, story rows are those of the flat run
    counts = {sp: int((P.split == sp).sum()) for sp in ["train", "val", "test"]}
    res = {"stories_in_flat_run": M, "pairs_in_first_run": {k: info[k] for k in ["train", "val", "test"]}, "pairs_used": counts}
    say(f"flat run: {M} stories | pairs with both stories in it:", counts, "| in the first run:", res["pairs_in_first_run"])
    assert min(counts.values()) >= 200, "too few complete pairs in the flat run to train and test a probe"

    # ---- the two runs must agree where the text did not change
    raw = pd.read_parquet("data/litbench/train.parquet", columns=["chosen_story", "rejected_story"])
    same = {story_key(t) for t in pd.unique(pd.concat([raw.chosen_story, raw.rejected_story])) if t == flatten(t)}
    del raw
    j = np.array([i for i, k in enumerate(fkeys) if k in same], dtype=int)
    ft, ot = np.load(f"{FCACHE}/n_tokens.npy"), np.load(f"{CACHE}/n_tokens.npy")[o]
    a = np.load(f"{FCACHE}/whole_mean.npy", mmap_mode="r")[j].astype(np.float32)
    b = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r")[o[j]].astype(np.float32)
    off = float((np.abs(a - b) > 2e-3 * np.abs(b) + 1e-3).mean()) if len(j) else None
    chk = {"stories_with_the_same_text_in_both_runs": int(len(j)), "their_token_counts_are_equal": bool((ft[j] == ot[j]).all()),
           "share_of_their_feature_values_that_differ": off}
    chk["passed"] = bool(len(j) > 0 and chk["their_token_counts_are_equal"] and off < 1e-3)
    other = np.setdiff1d(np.arange(M), j)
    res["check"] = chk
    res["tokens"] = {"median_original": float(np.median(ot)), "median_flat": float(np.median(ft)),
                     "mean_share_of_tokens_removed": float(1 - ft[other].sum() / ot[other].sum()) if len(other) else None,
                     "stories_with_more_tokens_when_flat": int((ft > ot).sum())}
    say("check on stories whose text is the same in both runs:", chk, "->", "PASSED" if chk["passed"] else "DIFFERS: do not trust the comparison below")
    say("tokens:", res["tokens"])

    # ---- the same probes on the same pairs, once per text form
    tr, va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
    te = P[P.split == "test"]
    tr_rows = np.union1d(*tr)
    forms = {"original": (CACHE, o), "flat": (FCACHE, np.arange(M))}
    kinds = ["mean", "dense"] + ([f"part{p}" for p in range(1, 6)] if "parts" in which else [])
    label = lambda kind: {"mean": "sae", "dense": "dense"}.get(kind, f"sae {kind}")
    H = hanna_frame() if os.path.exists(f"{HCACHE}/keys.txt") else None
    models, scores, transfer, shift = {}, {"key": fkeys}, [], {"feature": np.arange(16384)}
    res["models"] = {}
    for form, (cache, rows) in forms.items():
        fire, mean_act = usage(cache, rows[tr_rows])
        keep = np.flatnonzero(fire >= MIN_ACTIVE)
        shift[f"fires_in_{form}"], shift[f"mean_activation_{form}"] = fire, mean_act
        say(f"{form}: SAE features firing in at least {MIN_ACTIVE:.0%} of the {len(tr_rows)} training stories: {len(keep)}")
        for kind in kinds:
            t0, name = time.time(), f"{form} {label(kind)}"
            X = inputs(kind, cache, rows, keep)
            mu, sd = standardise(X, tr_rows)
            w, lam, path = fit_path(X, tr, va, LAMS)
            s = X @ w.astype(np.float32)
            del X
            scores[name] = s
            models[form, kind] = dict(w=w, mu=mu, sd=sd, keep=keep)
            r = report(P, s)
            r.update(inputs=int(len(w)), lam=lam, path=path)
            res["models"][name] = r
            np.savez_compressed(f"{OUT}/weights_{name.replace(' ', '_')}.npz", w=w, mu=mu, sd=sd, keep=keep, lam=lam)
            say(f"{name:16s} inputs {len(w):6d} | lam {lam:.0e} | val {r['val']['accuracy']:.3f} | test {r['test']['accuracy']:.3f} "
                f"[{r['test']['ci95'][0]:.3f}, {r['test']['ci95'][1]:.3f}] | {time.time() - t0:.0f}s")
            if kind == "mean":
                full = np.full(16384, np.nan)
                full[keep] = w
                shift[f"weight_{form}"] = full
            if H is not None and kind in ("mean", "dense"):       # HANNA's texts are flat already: one set of features
                Xh = design(kind, HCACHE, keep)
                apply_scale(Xh, mu, sd)
                rows_h, extra = hanna_eval(H, Xh @ w.astype(np.float32))
                r["hanna"] = extra
                transfer.extend({"model": name, **row} for row in rows_h)
                e = next(row for row in rows_h if row["criterion"] == "Engagement")
                say(f"   on HANNA, Engagement: human {e['human']:+.3f} [{e['human_lo']:+.3f}, {e['human_hi']:+.3f}] | beyond length "
                    f"{e['human_beyond_length']:+.3f} | system {e['system']:+.3f} | within system {e['system_within_source']:+.3f} | all {e['all']:+.3f}")

    # ---- flat minus original, on the same test pairs
    margin = lambda s: s[te.c.to_numpy()] - s[te.r.to_numpy()]
    res["flat_minus_original"] = {}
    for kind in kinds:
        f, g = scores[f"flat {label(kind)}"], scores[f"original {label(kind)}"]
        d = gain(P, f, g)
        d["same_story_picked"] = float(((margin(f) > 0) == (margin(g) > 0)).mean())
        res["flat_minus_original"][label(kind)] = d
        say(f"flat minus original, {label(kind):10s}: {d['gain']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | same story picked in {d['same_story_picked']:.1%} of test pairs")

    # ---- each probe read on the other text form
    res["other_text_form"] = {}
    for kind in ["mean", "dense"]:
        for a, b in [("original", "flat"), ("flat", "original")]:
            m, (cache, rows) = models[a, kind], forms[b]
            X = inputs(kind, cache, rows, m["keep"])
            apply_scale(X, m["mu"], m["sd"])
            s = X @ m["w"].astype(np.float32)
            del X
            name = f"{label(kind)}: weights from {a} text, features from {b} text"
            scores[name] = s
            res["other_text_form"][name] = {"accuracy": acc(margin(s)), "ci95": cluster_ci(te.group.to_numpy(), lambda i: acc(margin(s)[i]))}
            say(f"{name}: test {res['other_text_form'][name]['accuracy']:.3f}")

    # ---- baselines and the full probe from the first run, on these test pairs (all were trained on every training pair)
    res["first_run_scores_on_these_test_pairs"] = {}
    for fname, col in [("scores_words.csv", "words"), ("scores_layout.csv", "layout"), ("scores.csv", "sae_mean"), ("scores.csv", "dense")]:
        path = f"{RES}/litbench_probe/{fname}"
        if not os.path.exists(path):
            continue
        b = pd.read_csv(path, usecols=["key", col]).set_index("key")[col].reindex(fkeys).to_numpy()
        if np.isnan(b).any():
            continue
        row = {"accuracy": acc(margin(b)), "ci95": cluster_ci(te.group.to_numpy(), lambda i: acc(margin(b)[i])),
               "flat_sae_minus_this": gain(P, scores["flat sae"], b)}
        res["first_run_scores_on_these_test_pairs"][col] = row
        say(f"first run's {col:9s}: test {row['accuracy']:.3f} | flat sae minus this {row['flat_sae_minus_this']['gain']:+.3f} "
            f"[{row['flat_sae_minus_this']['ci95'][0]:+.3f}, {row['flat_sae_minus_this']['ci95'][1]:+.3f}]")

    # ---- each fifth alone: does the last fifth still lead?
    if "parts" in which:
        res["parts"] = {}
        for form in forms:
            hit = np.column_stack([margin(scores[f"{form} sae part{p}"]) > 0 for p in range(1, 6)]).astype(float)
            lead = hit[:, 4] - hit[:, :4].mean(1)
            res["parts"][form] = {"accuracy_of_each_fifth": hit.mean(0).tolist(), "last_fifth_minus_mean_of_others": float(lead.mean()),
                                  "ci95": cluster_ci(te.group.to_numpy(), lambda i: float(lead[i].mean()))}
            say(f"{form}: each fifth alone", np.round(hit.mean(0), 3).tolist(), "| last minus the others",
                f"{lead.mean():+.3f} [{res['parts'][form]['ci95'][0]:+.3f}, {res['parts'][form]['ci95'][1]:+.3f}]")

    pd.DataFrame(scores).to_csv(f"{OUT}/scores.csv", index=False)
    pd.DataFrame(shift).to_csv(f"{OUT}/feature_shift.csv", index=False)
    if transfer:
        pd.DataFrame(transfer).to_csv(f"{OUT}/hanna_transfer.csv", index=False)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
