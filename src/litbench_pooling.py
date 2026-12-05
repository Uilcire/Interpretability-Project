"""Other ways than the mean to turn the SAE features of a story's tokens into one row per story.

    PYTHONPATH=src .venv/bin/python src/litbench_pooling.py

The probes so far use, for each SAE feature, its mean over all tokens of the story. The first run also saved the largest
value of each feature in the story and its mean in each of five equal parts. This script fits the same pairwise probe
(probe_litbench.py: weights on the training pairs, strength on the validation pairs, accuracy on the test pairs) on:

  mean        the mean over the story (the probe used so far)
  max         the largest value in the story: does the feature fire strongly anywhere?
  fired       1 if the feature fires anywhere in the story, else 0
  peak part   the largest of the five part means: how strong is the feature where it is strongest?
  spread      the SD of the five part means: is the feature even across the story or packed into one part?
  mean + max  both together, one probe

(The cache holds log(1 + value) for the mean, the max and the part means, and the probes use those numbers as they are.)

and asks whether each adds to the mean (two scores combined on the validation pairs). None of these inputs depends on
the order of the parts, so a gain here would be about how concentrated a feature is, not about what comes first.

Writes results/litbench_pooling/: results.json, log.txt, scores.csv.
"""
import json
import os
import time

import numpy as np
import pandas as pd

import litbench_story_level as sl
from litbench_story_level import Run, fires, fit, rows_of, show_gain, show_stack
from probe_litbench import CACHE, MIN_ACTIVE, RES, load_pairs

OUT = f"{RES}/litbench_pooling"


def parts(keep, how, block=1024):
    """A summary over the five part means of every story, for the kept features."""
    sm = np.load(f"{CACHE}/slice_mean.npy", mmap_mode="r")
    out = np.empty((sm.shape[0], len(keep)), np.float32)
    for i in range(0, sm.shape[0], block):
        b = np.asarray(sm[i:i + block], np.float32)[:, :, keep]
        out[i:i + block] = b.std(1) if how == "spread" else b.max(1)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    sl.LOG[0] = f"{OUT}/log.txt"
    open(sl.LOG[0], "w").close()
    say, t0 = sl.say, time.time()
    P0, S, _ = load_pairs()
    run = Run(S.key.tolist(), P0, S)
    res, scores = {"stories": run.M, "pairs": run.counts, "models": {}}, {}
    keep = np.flatnonzero(fires(CACHE, run.tr_rows) >= MIN_ACTIVE)
    res["sae_features_kept"] = int(len(keep))
    say(f"{run.M:,} stories | pairs {run.counts} | SAE features that fire in at least {MIN_ACTIVE:.0%} of the training stories: {len(keep):,}")
    L = lambda name: np.load(f"{CACHE}/{name}.npy", mmap_mode="r")

    fit(run, "mean", rows_of(L("whole_mean"), run.o, keep), res, scores)
    X = rows_of(L("whole_max"), run.o, keep)
    B = (X > 0).astype(np.float32)
    fit(run, "max", X, res, scores)
    del X
    fit(run, "fired", B, res, scores)
    del B
    for name in ["peak part", "spread"]:
        X = parts(keep, name)
        fit(run, name, X, res, scores)
        del X
    X = np.empty((run.M, 2 * len(keep)), np.float32)
    X[:, :len(keep)] = rows_of(L("whole_mean"), run.o, keep)
    X[:, len(keep):] = rows_of(L("whole_max"), run.o, keep)
    fit(run, "mean + max, one probe", X, res, scores)
    del X

    say("")
    for name in ["max", "fired", "peak part", "spread", "mean + max, one probe"]:
        show_gain(run, res, f"{name} minus mean", name, "mean", scores)
    for name in ["max", "fired", "peak part", "spread"]:
        show_stack(run, res, "mean", name, scores)

    pd.DataFrame({"key": run.keys, **scores}).to_csv(f"{OUT}/scores.csv", index=False, float_format="%.6g")
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"wrote {OUT}/results.json, scores.csv and log.txt ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
