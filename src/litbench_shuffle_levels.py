"""At which scale does the order of a story matter to the probe? Four shuffles of the same stories, from coarse to fine.

    PYTHONPATH=src .venv/bin/python src/litbench_cache.py litbench_wordshuf litbench_parashuf litbench_allshuf   # once
    PYTHONPATH=src .venv/bin/python src/litbench_shuffle_levels.py

Each run read every LitBench story again with one kind of unit in random order. The words, the length and the
positions of the line breaks are the same as in the original story; only the order changes.

  paragraphs                   the paragraphs in random order               (litbench_levels_colab.ipynb)
  sentences                    the sentences in random order                (litbench_story_level_colab.ipynb)
  words inside each sentence   each sentence keeps its place, its words are in random order   (litbench_levels_colab.ipynb)
  all words                    every word of the story in random order      (litbench_levels_colab.ipynb)

For each level, on the pairs whose two stories are in that run (weights fitted on the training pairs, L2 strength chosen
on the validation pairs, accuracy on the test pairs; prompts never cross splits):
  - a check on the stories that the shuffle left unchanged: their features must equal the first run's
  - a probe fitted and tested on the shuffled text, SAE features and dense activations, and its gap to the same probe
    fitted on the original text of the same stories
  - the original probe read on the shuffled text (how far the features move, in the probe's own terms)
  - how the original probe's score of a story changes
The first run's baselines (words, layout, length) are scored on the same test pairs: none of them can change under a
shuffle, because the words and the white space stay.

Writes results/litbench_shuffle_levels/: levels.json, ladder.csv, log_levels.txt, scores_<level>.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import litbench_story_level as L
from common import spearman
from litbench_cache import FOLDERS
from litbench_story_level import Run, fires, first_run_scores, fit, original, read_with, rows_of, say, show_gain
from probe_litbench import CACHE, DATA, MIN_ACTIVE, RES, load_pairs

LEVELS = [("paragraphs", "litbench_parashuf", "paragraphs.csv", "paragraphs"),
          ("sentences", "litbench_shuffled", "sentences.csv", "sentences"),
          ("words inside each sentence", "litbench_wordshuf", "words.csv", "words"),
          ("all words", "litbench_allshuf", "words.csv", "words")]
OUT = f"{RES}/litbench_shuffle_levels"


def level(label, name, unit_file, unit_col, P0, S):
    cache = f"{DATA}/cache/{name}"
    say(f"\n================ {label} ({name})")
    keys = open(f"{cache}/keys.txt").read().split()
    run = Run(keys, P0, S)
    res, scores = {"stories": run.M, "pairs_used": run.counts, "models": {}}, {}
    say(f"{run.M} stories | pairs with both stories in it: {run.counts}")

    # ---- the two runs must agree where the shuffle changed nothing
    units = pd.read_csv(f"{FOLDERS[name]}/{unit_file}", dtype={"key": str}).drop_duplicates("key").set_index("key").reindex(keys)
    changed, n_units = (units.changed.astype(str) != "False").to_numpy(), units[unit_col].to_numpy(float)
    j = np.flatnonzero(~changed)
    ft, ot = np.load(f"{cache}/n_tokens.npy"), np.load(f"{CACHE}/n_tokens.npy")[run.o]
    WA, WB = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r"), np.load(f"{cache}/whole_mean.npy", mmap_mode="r")
    chk = {"stories_the_shuffle_left_unchanged": int(len(j))}
    if len(j):
        a, b = WB[j].astype(np.float32), rows_of(WA, run.o[j])
        chk["their_token_counts_are_equal"] = bool((ft[j] == ot[j]).all())
        chk["share_of_their_feature_values_that_differ"] = float((np.abs(a - b) > 2e-3 * np.abs(b) + 1e-3).mean())
        chk["passed"] = bool(chk["their_token_counts_are_equal"] and chk["share_of_their_feature_values_that_differ"] < 1e-3)
    else:
        chk["passed"] = None                                   # nothing to compare: every story changed
    res["check"] = chk
    res["units"] = {"unit": unit_col, "median_per_story": float(np.nanmedian(n_units)), "stories_changed": int(changed.sum())}
    res["tokens"] = {"median_original": float(np.median(ot)), "median_shuffled": float(np.median(ft)), "mean_change_percent": float(100 * (ft - ot).mean() / ot.mean()),
                     "stories_with_more_tokens": int((ft > ot).sum()), "stories_with_fewer_tokens": int((ft < ot).sum()), "longest": int(ft.max())}
    say("check on stories the shuffle left unchanged:", chk, "->", {True: "PASSED", False: "DIFFERS: read this level with care", None: "no such story, so no check"}[chk["passed"]])
    say("units:", res["units"], "| tokens:", res["tokens"])

    # ---- the same probes on the same pairs, once per text form
    org = original(run, res, scores)
    fire = fires(cache, run.tr_rows)
    keep = np.flatnonzero(fire >= MIN_ACTIVE)
    res["sae_features_active_in_5_percent_of_training_stories"] = {"original": int(len(org["keep"])), "shuffled": int(len(keep)),
                                                                  "in_both": int(len(np.intersect1d(org["keep"], keep)))}
    say(f"SAE features active in at least {MIN_ACTIVE:.0%} of the training stories:", res["sae_features_active_in_5_percent_of_training_stories"])
    DB = np.load(f"{cache}/dense.npy", mmap_mode="r")
    every = np.arange(run.M)
    fit(run, "shuffled sae", rows_of(WB, every, keep), res, scores)
    fit(run, "shuffled dense", rows_of(DB, every), res, scores)
    show_gain(run, res, "shuffled minus original, sae", "shuffled sae", "original sae", scores)
    show_gain(run, res, "shuffled minus original, dense", "shuffled dense", "original dense", scores)

    # ---- the original probe read on the shuffled text
    res["original_probe_on_shuffled_text"] = {}
    for kind, f in [("sae", lambda: read_with(org["sae"], rows_of(WB, every, org["keep"]))), ("dense", lambda: read_with(org["dense"], rows_of(DB, every)))]:
        scores[f"original {kind} probe on shuffled text"] = f()
        res["original_probe_on_shuffled_text"][kind] = run.acc_m(run.margin(scores[f"original {kind} probe on shuffled text"]))
        say(f"original {kind} probe read on the shuffled text: test {res['original_probe_on_shuffled_text'][kind]['accuracy']:.3f}")
    first_run_scores(run, res, scores, "shuffled sae")

    # ---- the original probe's score of the same story, before and after
    s0, s1 = scores["original sae"], scores["original sae probe on shuffled text"]
    t, d = run.te_rows, s1 - s0
    res["score_of_the_original_probe"] = {
        "correlation_before_and_after_test_stories": float(np.corrcoef(s0[t], s1[t])[0, 1]),
        "mean_change_in_sd_of_score": float(d[t].mean() / s0[t].std()),
        "share_of_test_stories_scored_lower_after": float((d[t] < 0).mean()),
        "mean_change_of_winners_in_sd": float(d[run.te.c.to_numpy()].mean() / s0[t].std()),
        "mean_change_of_losers_in_sd": float(d[run.te.r.to_numpy()].mean() / s0[t].std()),
        "change_vs_number_of_units": spearman(d[t], n_units[t]) if np.isfinite(n_units[t]).all() else None}
    say("original sae probe, same story before and after:", {k: (round(v, 3) if v is not None else None) for k, v in res["score_of_the_original_probe"].items()})

    pd.DataFrame({"key": keys, **scores}).to_csv(f"{OUT}/scores_{name}.csv", index=False)
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    L.LOG[0] = f"{OUT}/log_levels.txt"
    open(L.LOG[0], "w").close()
    which = [x for x in LEVELS if os.path.exists(f"{DATA}/cache/{x[1]}/keys.txt")]
    missing = [x[0] for x in LEVELS if x not in which]
    if missing:
        say("no cache yet for:", missing)
    P0, S, _ = load_pairs()
    R = {label: level(label, name, uf, uc, P0, S) for label, name, uf, uc in which}
    json.dump(R, open(f"{OUT}/levels.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))

    # ---- the ladder
    rows = []
    for label, r in R.items():
        m, c = r["models"], r["comparisons"]
        f1 = r.get("first_run_scores_on_these_test_pairs", {})
        row = {"level": label, "test_pairs": r["pairs_used"]["test"], "stories_changed": r["units"]["stories_changed"], "check": r["check"]["passed"],
               "original_sae": m["original sae"]["test"]["accuracy"], "original_dense": m["original dense"]["test"]["accuracy"]}
        for kind in ("sae", "dense"):
            g = c[f"shuffled minus original, {kind}"]
            row.update({f"shuffled_{kind}": m[f"shuffled {kind}"]["test"]["accuracy"], f"shuffled_{kind}_lo": m[f"shuffled {kind}"]["test"]["ci95"][0],
                        f"shuffled_{kind}_hi": m[f"shuffled {kind}"]["test"]["ci95"][1], f"{kind}_minus_original": g["gain"],
                        f"{kind}_minus_original_lo": g["ci95"][0], f"{kind}_minus_original_hi": g["ci95"][1], f"{kind}_same_story_picked": g["same_story_picked"],
                        f"original_{kind}_probe_on_shuffled": r["original_probe_on_shuffled_text"][kind]["accuracy"]})
        for col in ("words", "layout", "length"):
            if col in f1:
                row[f"first_run_{col}"] = f1[col]["accuracy"]
                row[f"shuffled_sae_minus_{col}"] = f1[col]["shuffled sae minus this"]["gain"]
                row[f"shuffled_sae_minus_{col}_lo"], row[f"shuffled_sae_minus_{col}_hi"] = f1[col]["shuffled sae minus this"]["ci95"]
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/ladder.csv", index=False)
    say("\n================ the ladder (test accuracy; chance 0.5)")
    for r in rows:
        say(f"{r['level']:<28} sae {r['shuffled_sae']:.3f} [{r['shuffled_sae_lo']:.3f}, {r['shuffled_sae_hi']:.3f}]  minus original {r['sae_minus_original']:+.3f}"
            f" [{r['sae_minus_original_lo']:+.3f}, {r['sae_minus_original_hi']:+.3f}] | dense {r['shuffled_dense']:.3f}  minus original {r['dense_minus_original']:+.3f}"
            f" [{r['dense_minus_original_lo']:+.3f}, {r['dense_minus_original_hi']:+.3f}] | original probe on it: sae {r['original_sae_probe_on_shuffled']:.3f},"
            f" dense {r['original_dense_probe_on_shuffled']:.3f}"
            + (f" | sae minus the words baseline {r['shuffled_sae_minus_words']:+.3f} [{r['shuffled_sae_minus_words_lo']:+.3f}, {r['shuffled_sae_minus_words_hi']:+.3f}]"
               if "shuffled_sae_minus_words" in r else ""))
    if rows:
        r = rows[0]
        say(f"on the same test pairs: original text sae {r['original_sae']:.3f}, dense {r['original_dense']:.3f}"
            + "".join(f", first run's {c} {r[f'first_run_{c}']:.3f}" for c in ("words", "layout", "length") if f"first_run_{c}" in r))
    say(f"wrote {OUT}/levels.json, ladder.csv")


if __name__ == "__main__":
    main()
