"""Three story-level experiments on LitBench: sentence order, asking before reading out, and the plot alone.

    PYTHONPATH=src .venv/bin/python src/litbench_cache.py litbench_shuffled litbench_summary   # once, after the download
    PYTHONPATH=src .venv/bin/python src/litbench_story_level.py            # all three parts; or name some: shuffle ask summary

notebooks/litbench_story_level_colab.ipynb read the stories of the flat run again in three ways. A story has the
same key in every run. Each part keeps the pairs whose two stories are in the new run and fits the probes of
probe_litbench.py on exactly those pairs: weights fitted on the training pairs, L2 strength chosen on the validation
pairs, accuracy on the test pairs. Prompts never cross splits. "original" means the first run's features of the same
stories, fitted on the same pairs.

shuffle   The story with its sentences in random order (same words, same white space).
          - a check on the stories that the shuffle left unchanged
          - probes on the original and on the shuffled text, and shuffled minus original on the same test pairs
          - each probe read on the other text form
          - how far the original probe's score of a story moves when its sentences are shuffled
          - feature_shift.csv: how each SAE feature changes
ask       The story followed by a cue ("Summary: In this story," or "Review: I thought this story was"); the
          activations at the cue's last token, at two layers, and the SAE features there.
          - a check that the story mean saved by this run equals the first run's
          - a probe on each read-out: story mean, story's last token, each cue's last token, at each layer
          - a cue against the story's last token and against the story mean; review cue against plot cue
          - whether a cue read-out adds to the original probe (two scores combined on the validation pairs)
          - ask_cue_features.csv: the SAE features at the review cue with the largest weights
summary   A two-sentence plot summary of each story (written by the instruction-tuned model), read alone.
          - probes on the summary's features, against chance, against story length and against the summary's words
          - whether the summary adds to story length, and to the original probe
          - summary_examples.csv: summaries of some test pairs, to read

Writes results/litbench_story_level/: <part>.json, log_<part>.txt, scores_<part>.csv, and the csv files named above.
"""
import glob
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

from common import SEED, cluster_ci, spearman
from litbench_cache import FOLDERS
from litbench_features import N_FEATURES, _chunks, load_index
from probe_litbench import CACHE, DATA, LAMS, MIN_ACTIVE, RES, acc, apply_scale, fit_path, gain, load_pairs, report, standardise

SCACHE, UCACHE, ACACHE = [f"{DATA}/cache/litbench_{n}" for n in ["shuffled", "summary", "ask"]]
ASK_SRC, SUMTEXT = f"{DATA}/features/litbench_L12_ask", f"{DATA}/features/litbench_plot_summaries"
OUT = f"{RES}/litbench_story_level"
LOG = [None]


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(LOG[0], "a").write(msg + "\n")


def start(part):
    os.makedirs(OUT, exist_ok=True)
    LOG[0] = f"{OUT}/log_{part}.txt"
    open(LOG[0], "w").close()
    say(f"======== {part}")


class Run:
    """The stories and pairs of one new run. Story rows are numbered as in that run; `o` gives their rows in the first run."""

    def __init__(self, keys, P0, S):
        at = {k: i for i, k in enumerate(S.key)}
        assert all(k in at for k in keys), "the new run holds stories that the first run does not"
        self.keys, self.o, self.M = keys, np.array([at[k] for k in keys]), len(keys)
        to = np.full(len(S), -1)
        to[self.o] = np.arange(self.M)
        P = P0[(to[P0.c] >= 0) & (to[P0.r] >= 0)].reset_index(drop=True)
        P["c"], P["r"] = to[P.c], to[P.r]
        self.P, self.te = P, P[P.split == "test"]
        self.tr, self.va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
        self.tr_rows = np.union1d(*self.tr)
        self.te_rows = np.union1d(self.te.c, self.te.r)
        self.log_words = np.log(np.maximum(S.words.to_numpy(float)[self.o], 1))
        self.counts = {sp: int((P.split == sp).sum()) for sp in ["train", "val", "test"]}
        assert min(self.counts.values()) >= 200, f"too few complete pairs to train and test a probe: {self.counts}"

    def margin(self, s):
        return s[self.te.c.to_numpy()] - s[self.te.r.to_numpy()]

    def gain_m(self, m, m0):
        """Test accuracy of margins m minus that of margins m0, on the same test pairs."""
        d = (m > 0).astype(float) - (m0 > 0).astype(float)
        return {"gain": float(d.mean()), "ci95": cluster_ci(self.te.group.to_numpy(), lambda i: float(d[i].mean()))}

    def acc_m(self, m):
        return {"accuracy": acc(m), "ci95": cluster_ci(self.te.group.to_numpy(), lambda i: acc(m[i]))}

    def stack(self, parts):
        """Story scores combined with one weight each, fitted on the validation pairs. Returns the test margins and the weights.

        The scores' L2 strengths were chosen on the same validation pairs, so read a small gain with care."""
        va = self.P[self.P.split == "val"]
        D = lambda x: np.column_stack([s[x.c.to_numpy()] - s[x.r.to_numpy()] for s in parts.values()]).astype(np.float64)
        Dv, Dt = D(va), D(self.te)
        sc = Dv.std(0) + 1e-12
        w = minimize(lambda w: np.logaddexp(0, -(Dv / sc) @ w).mean(), np.ones(Dv.shape[1]), method="L-BFGS-B").x
        return (Dt / sc) @ w, dict(zip(parts, (w / np.abs(w).sum()).round(3).tolist()))


def rows_of(arr, rows, cols=None, block=2048):
    """arr[rows][:, cols] as 32-bit floats, read from disk a block of rows at a time."""
    out = np.empty((len(rows), arr.shape[1] if cols is None else len(cols)), np.float32)
    for i in range(0, len(rows), block):
        b = arr[rows[i:i + block]]
        out[i:i + block] = b if cols is None else b[:, cols]
    return out


def fires(cache, rows, block=2048):
    """Share of the given stories in which each SAE feature is active (its mean over the story is above 0)."""
    wm = np.load(f"{cache}/whole_mean.npy", mmap_mode="r")
    n = np.zeros(wm.shape[1])
    for i in range(0, len(rows), block):
        n += (wm[rows[i:i + block]] > 0).sum(0)
    return n / len(rows)


def fit(run, name, X, res, scores, lams=LAMS):
    """Fit one probe on inputs X (one row per story; changed in place) and report it. Returns its weights and scaling."""
    t0 = time.time()
    mu, sd = standardise(X, run.tr_rows)
    w, lam, path = fit_path(X, run.tr, run.va, lams)
    s = X @ w.astype(np.float32)
    r = report(run.P, s)
    r.update(inputs=int(len(w)), lam=lam, path=path, score_vs_story_length=spearman(s[run.te_rows], run.log_words[run.te_rows]))
    res["models"][name], scores[name] = r, s
    sub = r["test_subsets"]
    say(f"{name:34s} inputs {len(w):6d} | lam {lam:.0e} | val {r['val']['accuracy']:.3f} | test {r['test']['accuracy']:.3f} "
        f"[{r['test']['ci95'][0]:.3f}, {r['test']['ci95'][1]:.3f}] | length gap <100 words {sub['length gap <100 words']['accuracy'] or float('nan'):.3f} "
        f"| score vs story length {r['score_vs_story_length']:+.2f} | {time.time() - t0:.0f}s")
    return dict(w=w, mu=mu, sd=sd)


def read_with(model, X):
    """Scores of inputs X (changed in place) under a fitted probe."""
    apply_scale(X, model["mu"], model["sd"])
    return X @ model["w"].astype(np.float32)


_ORIGINAL = {}


def original(run, res, scores):
    """The first run's features of these stories, fitted on these pairs: SAE (mean over the story) and dense."""
    kid = hash(tuple(run.keys))
    if kid not in _ORIGINAL:
        fire = fires(CACHE, run.o[run.tr_rows])
        keep = np.flatnonzero(fire >= MIN_ACTIVE)
        say(f"original: SAE features active in at least {MIN_ACTIVE:.0%} of the {len(run.tr_rows)} training stories: {len(keep)}")
        tmp_r, tmp_s = {"models": {}}, {}
        L = lambda name: np.load(f"{CACHE}/{name}.npy", mmap_mode="r")
        sae = fit(run, "original sae", rows_of(L("whole_mean"), run.o, keep), tmp_r, tmp_s)
        dense = fit(run, "original dense", rows_of(L("dense"), run.o), tmp_r, tmp_s)
        _ORIGINAL[kid] = dict(fire=fire, keep=keep, sae=sae, dense=dense, res=tmp_r["models"], scores=tmp_s)
    else:
        say("original sae and original dense: fitted above on the same stories and pairs")
    o = _ORIGINAL[kid]
    res["models"].update(o["res"])
    scores.update(o["scores"])
    return o


def first_run_scores(run, res, scores, against):
    """Baselines and probes of the first run (trained on every training pair), on these test pairs."""
    res["first_run_scores_on_these_test_pairs"] = {}
    for fname, col in [("scores_words.csv", "words"), ("scores_layout.csv", "layout"), ("scores.csv", "length"), ("scores.csv", "sae_mean"), ("scores.csv", "dense")]:
        path = f"{RES}/litbench_probe/{fname}"
        if not os.path.exists(path):
            continue
        b = pd.read_csv(path, usecols=["key", col]).set_index("key")[col].reindex(run.keys).to_numpy()
        if np.isnan(b).any():
            continue
        row = run.acc_m(run.margin(b))
        row[f"{against} minus this"] = gain(run.P, scores[against], b)
        res["first_run_scores_on_these_test_pairs"][col] = row
        scores[f"first run's {col}"] = b
        g = row[f"{against} minus this"]
        say(f"first run's {col:9s}: test {row['accuracy']:.3f} | {against} minus this {g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]")


def descriptions():
    path = f"{RES}/litbench_probe/descriptions.json"
    return {int(k): " ".join(v["description"].split()) for k, v in json.load(open(path)).items()} if os.path.exists(path) else {}


def show_gain(run, res, label, a, b, scores):
    g = gain(run.P, scores[a], scores[b])
    g["same_story_picked"] = float(((run.margin(scores[a]) > 0) == (run.margin(scores[b]) > 0)).mean())
    res.setdefault("comparisons", {})[label] = g
    say(f"{label}: {g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | same story picked in {g['same_story_picked']:.1%} of test pairs")


def show_stack(run, res, base, extra, scores):
    """Does `extra` add to `base`? Both combined on the validation pairs, against `base` alone."""
    m, w = run.stack({base: scores[base], extra: scores[extra]})
    row = {**run.acc_m(m), "weights": w, "gain_over_first_alone": run.gain_m(m, run.margin(scores[base]))}
    res.setdefault("combined", {})[f"{base} + {extra}"] = row
    g = row["gain_over_first_alone"]
    say(f"{base} + {extra}: test {row['accuracy']:.3f} | weights {w} | gain over {base} alone {g['gain']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]")


def finish(part, res, scores, keys):
    pd.DataFrame({"key": keys, **scores}).to_csv(f"{OUT}/scores_{part}.csv", index=False)
    json.dump(res, open(f"{OUT}/{part}.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"wrote {OUT}/{part}.json")


# ---------------------------------------------------------------- 1. sentences in random order

def feature_shift(run, block=1024):
    """For every SAE feature: its value (log(1 + mean activation over the story)) in the original and the shuffled text."""
    A, B = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r"), np.load(f"{SCACHE}/whole_mean.npy", mmap_mode="r")
    z = lambda: np.zeros(A.shape[1])
    sa, sb, saa, sbb, sab, sdd, na, nb = z(), z(), z(), z(), z(), z(), z(), z()
    for i in range(0, run.M, block):
        a, b = A[run.o[i:i + block]].astype(np.float64), B[i:i + block].astype(np.float64)
        d = b - a
        sa += a.sum(0); sb += b.sum(0); saa += (a * a).sum(0); sbb += (b * b).sum(0); sab += (a * b).sum(0); sdd += (d * d).sum(0)
        na += (a > 0).sum(0); nb += (b > 0).sum(0)
    n = run.M
    ma, mb = sa / n, sb / n
    va, vb, vd = np.maximum(saa / n - ma ** 2, 0), np.maximum(sbb / n - mb ** 2, 0), np.maximum(sdd / n - (mb - ma) ** 2, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame({"feature": np.arange(A.shape[1]), "active_in_original": na / n, "active_in_shuffled": nb / n,
                             "mean_original": ma, "mean_shuffled": mb, "change": mb - ma,
                             "change_in_sd_between_stories": (mb - ma) / np.sqrt(va),      # 1 = as large as a typical difference between two stories
                             "change_in_sd_of_change": (mb - ma) / np.sqrt(vd),            # how consistent the change is from story to story
                             "same_story_correlation": (sab / n - ma * mb) / np.sqrt(va * vb)})


def part_shuffle(P0, S):
    start("shuffle")
    assert os.path.exists(f"{SCACHE}/keys.txt"), f"{SCACHE} is missing: run src/litbench_cache.py litbench_shuffled first"
    keys = open(f"{SCACHE}/keys.txt").read().split()
    run = Run(keys, P0, S)
    res, scores = {"stories": run.M, "pairs_used": run.counts, "models": {}}, {}
    say(f"shuffled run: {run.M} stories | pairs with both stories in it: {run.counts}")

    # ---- the two runs must agree where the shuffle changed nothing
    sent = pd.read_csv(f"{FOLDERS['litbench_shuffled']}/sentences.csv", dtype={"key": str}).drop_duplicates("key").set_index("key").reindex(keys)
    changed, n_sent = (sent.changed.astype(str) != "False").to_numpy(), sent.sentences.to_numpy(float)
    j = np.flatnonzero(~changed)
    ft, ot = np.load(f"{SCACHE}/n_tokens.npy"), np.load(f"{CACHE}/n_tokens.npy")[run.o]
    WA, WB = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r"), np.load(f"{SCACHE}/whole_mean.npy", mmap_mode="r")
    a, b = WB[j].astype(np.float32), rows_of(WA, run.o[j])
    off = float((np.abs(a - b) > 2e-3 * np.abs(b) + 1e-3).mean()) if len(j) else None
    chk = {"stories_the_shuffle_left_unchanged": int(len(j)), "their_token_counts_are_equal": bool((ft[j] == ot[j]).all()),
           "share_of_their_feature_values_that_differ": off}
    chk["passed"] = bool(len(j) > 0 and chk["their_token_counts_are_equal"] and off < 1e-3)
    res["check"] = chk
    res["sentences"] = {"median_per_story": float(np.nanmedian(n_sent)), "stories_changed": int(changed.sum())}
    res["tokens"] = {"median_original": float(np.median(ot)), "median_shuffled": float(np.median(ft)),
                     "stories_with_the_same_count": float((ft == ot).mean()), "mean_change": float((ft - ot).mean()),
                     "largest_change": int(np.abs(ft - ot).max())}
    say("check on stories the shuffle left unchanged:", chk, "->", "PASSED" if chk["passed"] else "DIFFERS: read the comparison below with care")
    say("sentences:", res["sentences"], "| tokens:", res["tokens"])

    # ---- the same probes on the same pairs, once per text form
    org = original(run, res, scores)
    fire = fires(SCACHE, run.tr_rows)
    keep = np.flatnonzero(fire >= MIN_ACTIVE)
    say(f"shuffled: SAE features active in at least {MIN_ACTIVE:.0%} of the {len(run.tr_rows)} training stories: {len(keep)}")
    DB = np.load(f"{SCACHE}/dense.npy", mmap_mode="r")
    every = np.arange(run.M)
    sae = fit(run, "shuffled sae", rows_of(WB, every, keep), res, scores)
    dense = fit(run, "shuffled dense", rows_of(DB, every), res, scores)
    for name, m in [("original_sae", org["sae"]), ("shuffled_sae", sae)]:
        np.savez_compressed(f"{OUT}/weights_{name}.npz", keep=org["keep"] if name.startswith("original") else keep, **m)
    show_gain(run, res, "shuffled minus original, sae", "shuffled sae", "original sae", scores)
    show_gain(run, res, "shuffled minus original, dense", "shuffled dense", "original dense", scores)

    # ---- each probe read on the other text form
    res["other_text_form"] = {}
    DA = np.load(f"{CACHE}/dense.npy", mmap_mode="r")
    cross = {"sae: weights from original text, features from shuffled text": lambda: read_with(org["sae"], rows_of(WB, every, org["keep"])),
             "sae: weights from shuffled text, features from original text": lambda: read_with(sae, rows_of(WA, run.o, keep)),
             "dense: weights from original text, features from shuffled text": lambda: read_with(org["dense"], rows_of(DB, every)),
             "dense: weights from shuffled text, features from original text": lambda: read_with(dense, rows_of(DA, run.o))}
    for name, f in cross.items():
        scores[name] = f()
        res["other_text_form"][name] = run.acc_m(run.margin(scores[name]))
        say(f"{name}: test {res['other_text_form'][name]['accuracy']:.3f}")
    first_run_scores(run, res, scores, "shuffled sae")

    # ---- the original probe's score of the same story, before and after the shuffle
    s0, s1 = scores["original sae"], scores["sae: weights from original text, features from shuffled text"]
    t, d = run.te_rows, s1 - s0
    m0, m1 = run.margin(s0), run.margin(s1)
    res["score_of_the_original_probe"] = {
        "correlation_before_and_after_test_stories": float(np.corrcoef(s0[t], s1[t])[0, 1]),
        "mean_change_in_sd_of_score": float(d[t].mean() / s0[t].std()),
        "share_of_test_stories_scored_lower_after": float((d[t] < 0).mean()),
        "mean_change_of_winners_in_sd": float(d[run.te.c.to_numpy()].mean() / s0[t].std()),
        "mean_change_of_losers_in_sd": float(d[run.te.r.to_numpy()].mean() / s0[t].std()),
        "mean_test_margin_before": float(m0.mean()), "mean_test_margin_after": float(m1.mean()),
        "change_vs_number_of_sentences": spearman(d[t], n_sent[t]) if np.isfinite(n_sent[t]).all() else None}
    say("original sae probe, same story before and after the shuffle:", {k: (round(v, 3) if v is not None else None) for k, v in res["score_of_the_original_probe"].items()})

    # ---- every SAE feature in the two text forms
    F = feature_shift(run)
    for name, m, kp in [("original", org["sae"], org["keep"]), ("shuffled", sae, keep)]:
        col = np.full(len(F), np.nan)
        col[kp] = m["w"]
        F[f"weight_{name}"] = col
    sd = np.full(len(F), np.nan)
    sd[org["keep"]] = org["sae"]["sd"]
    F["moves_original_score_by"] = F.weight_original * F.change / sd      # sums to the mean change of the original probe's score
    desc = descriptions()
    F["description"] = F.feature.map(desc).fillna("")
    F.to_csv(f"{OUT}/feature_shift.csv", index=False)
    K = F[F.weight_original.notna()]                     # the features the original probe uses
    res["features"] = {
        "kept": int(len(K)),
        "median_same_story_correlation": float(K.same_story_correlation.median()),
        "share_with_change_above_half_sd_between_stories": float((K.change_in_sd_between_stories.abs() > 0.5).mean()),
        "share_with_change_above_one_sd_between_stories": float((K.change_in_sd_between_stories.abs() > 1).mean()),
        "weight_original_vs_size_of_change": spearman(K.weight_original.abs().to_numpy(), K.change_in_sd_between_stories.abs().to_numpy()),
        "weight_original_vs_weight_shuffled": spearman(K.weight_original.to_numpy(), K.weight_shuffled.fillna(0).to_numpy()),
        "sum_of_moves_original_score_by": float(F.moves_original_score_by.sum())}
    say("features:", {k: round(v, 3) for k, v in res["features"].items()})
    cols = ["feature", "active_in_original", "active_in_shuffled", "change_in_sd_between_stories", "same_story_correlation", "weight_original", "description"]
    for title, T in [("features that fall most when the sentences are shuffled", K.sort_values("change_in_sd_between_stories").head(12)),
                     ("features that rise most when the sentences are shuffled", K.sort_values("change_in_sd_between_stories").tail(12).iloc[::-1]),
                     ("features that move the original probe's score most", K.reindex(K.moves_original_score_by.abs().sort_values(ascending=False).index).head(12))]:
        say(f"-- {title}")
        say(T[cols + ["moves_original_score_by"]].round(4).to_string(index=False, max_colwidth=70))
        res["features"][title] = T[cols + ["moves_original_score_by"]].to_dict("records")
    finish("shuffle", res, scores, keys)


# ---------------------------------------------------------------- 2. ask, then read

def build_ask_cache():
    """Unpack data/features/litbench_L12_ask into plain arrays in data/cache/litbench_ask."""
    os.makedirs(ACACHE, exist_ok=True)
    idx = load_index(ASK_SRC).drop_duplicates("key").sort_values(["chunk", "position"]).reset_index(drop=True)
    files, n, t0 = _chunks(ASK_SRC), len(idx), time.time()
    assert n, f"no saved stories in {ASK_SRC}"
    with np.load(files[idx.chunk.iat[0]]) as f:
        H, layers = f["story_mean"].shape[1], f["layers"].tolist()
        cues = [k[:-len("_last")] for k in f.files if k.endswith("_last") and "sae" not in k and k != "story_last"]
    new = lambda name: np.lib.format.open_memmap(f"{ACACHE}/{name}.npy", mode="w+", dtype=np.float16, shape=(n, 2, H))
    dense = {name: new(name) for name in ["story_last", "story_mean"] + [f"{q}_last" for q in cues]}
    sp = {(q, kind): [] for q in cues for kind in ["last", "mean"]}
    n_tok = np.zeros(n, np.int32)
    for c, g in idx.groupby("chunk", sort=True):
        with np.load(files[c]) as f:
            z = {k: f[k] for k in f.files}
        assert z["keys"].tolist() == g.key.tolist(), f"chunk {c} does not match the index"
        a, b, k = g.index[0], g.index[-1] + 1, len(g)
        dense["story_last"][a:b] = z["story_last"]
        dense["story_mean"][a:b, 0], dense["story_mean"][a:b, 1] = z["story_mean"], z["story_mean_late"]
        n_tok[a:b] = z["n_tokens"]
        for q in cues:
            dense[f"{q}_last"][a:b] = z[f"{q}_last"]
            for kind in ["last", "mean"]:
                p = f"{q}_sae_{kind}"
                sp[q, kind].append(sparse.csr_matrix((np.log1p(z[p + "_val"].astype(np.float32)), z[p + "_feat"].astype(np.int32), z[p + "_ptr"]),
                                                     shape=(k, N_FEATURES)))
    for m in dense.values():
        m.flush()
    for (q, kind), parts in sp.items():
        sparse.save_npz(f"{ACACHE}/{q}_sae_{kind}.npz", sparse.vstack(parts).tocsr())
    np.save(f"{ACACHE}/n_tokens.npy", n_tok)
    json.dump({"layers": layers, "cues": cues}, open(f"{ACACHE}/meta.json", "w"))
    open(f"{ACACHE}/keys.txt", "w").write("\n".join(idx.key.tolist()) + "\n")
    print(f"ask: {n} stories from {len(files)} files -> {ACACHE}  ({time.time() - t0:.0f}s)", flush=True)


def part_ask(P0, S, rebuild=False):
    start("ask")
    assert glob.glob(f"{ASK_SRC}/chunk_*.npz"), f"{ASK_SRC} has no files: download the folder litbench_L12_ask first"
    if rebuild or not os.path.exists(f"{ACACHE}/keys.txt"):
        build_ask_cache()
    keys, meta = open(f"{ACACHE}/keys.txt").read().split(), json.load(open(f"{ACACHE}/meta.json"))
    run = Run(keys, P0, S)
    (l0, l1), cues = meta["layers"], meta["cues"]
    cfg = json.load(open(f"{ASK_SRC}/run_config.json")) if os.path.exists(f"{ASK_SRC}/run_config.json") else {}
    res, scores = {"stories": run.M, "pairs_used": run.counts, "layers": [l0, l1], "cues": cfg.get("questions", cues), "models": {}}, {}
    say(f"ask run: {run.M} stories | pairs with both stories in it: {run.counts} | layers {l0} and {l1} | cues: {res['cues']}")
    L = lambda name: np.load(f"{ACACHE}/{name}.npy", mmap_mode="r")

    # ---- the story mean of this run against the first run's (same text, same model, same layer)
    a, b = np.array(L("story_mean")[:, 0], np.float32), rows_of(np.load(f"{CACHE}/dense.npy", mmap_mode="r"), run.o)
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    chk = {"token_counts_are_equal": float((np.load(f"{ACACHE}/n_tokens.npy") == np.load(f"{CACHE}/n_tokens.npy")[run.o]).mean()),
           "share_of_values_that_differ": float((np.abs(a - b) > 2e-3 * np.abs(b) + 1e-3).mean()),
           "lowest_cosine_between_the_two_runs": float(cos.min()), "median_cosine": float(np.median(cos))}
    chk["passed"] = bool(chk["token_counts_are_equal"] > 0.999 and chk["lowest_cosine_between_the_two_runs"] > 0.999)
    res["check"] = chk
    del a, b
    say(f"check, story mean at layer {l0} against the first run:", chk, "->", "PASSED" if chk["passed"] else "DIFFERS: read the results below with care")

    # ---- one probe per read-out
    org = original(run, res, scores)
    name_of = {}
    for arr, what in [("story_mean", "story mean")] + [("story_last", "story's last token")] + [(f"{q}_last", f"{q} cue's last token") for q in cues]:
        for li, layer in enumerate([l0, l1]):
            name_of[arr, li] = f"{what}, layer {layer}"
            fit(run, name_of[arr, li], np.array(L(arr)[:, li], np.float32), res, scores)
    if len(cues) > 1:
        fit(run, f"all cues' last tokens, layer {l1}", np.concatenate([np.array(L(f"{q}_last")[:, 1], np.float32) for q in cues], 1), res, scores)
    sae_models = {}
    for q, kind in itertools.product(cues, ["last", "mean"]):
        M = sparse.load_npz(f"{ACACHE}/{q}_sae_{kind}.npz")
        fire = np.asarray((M[run.tr_rows] > 0).mean(0)).ravel()
        keep = np.flatnonzero(fire >= MIN_ACTIVE)
        name = f"{q} cue, sae at its last token" if kind == "last" else f"{q} cue, sae mean over its tokens"
        sae_models[q, kind] = dict(fit(run, name, M[:, keep].toarray().astype(np.float32), res, scores), keep=keep, fire=fire, name=name)

    # ---- comparisons on the same test pairs
    late = lambda arr: name_of[arr, 1]
    for q in cues:
        show_gain(run, res, f"{q} cue minus story's last token, layer {l1}", late(f"{q}_last"), late("story_last"), scores)
        show_gain(run, res, f"{q} cue minus story mean, layer {l1}", late(f"{q}_last"), late("story_mean"), scores)
        show_gain(run, res, f"{q} cue, layer {l1} minus layer {l0}", late(f"{q}_last"), name_of[f"{q}_last", 0], scores)
        show_gain(run, res, f"{q} cue (layer {l1}) minus original sae", late(f"{q}_last"), "original sae", scores)
    show_gain(run, res, f"story mean, layer {l1} minus layer {l0}", late("story_mean"), name_of["story_mean", 0], scores)
    for q, q2 in itertools.combinations(cues, 2):
        show_gain(run, res, f"{q2} cue minus {q} cue, layer {l1}", late(f"{q2}_last"), late(f"{q}_last"), scores)
    for q in cues:
        show_stack(run, res, "original sae", late(f"{q}_last"), scores)
        show_stack(run, res, late("story_mean"), late(f"{q}_last"), scores)
        show_stack(run, res, late("story_last"), late(f"{q}_last"), scores)
    first_run_scores(run, res, scores, late(f"{cues[-1]}_last"))

    # ---- the SAE features at each cue's last token with the largest weights
    desc, rows = descriptions(), []
    for q in cues:
        m = sae_models[q, "last"]
        M = sparse.load_npz(f"{ACACHE}/{q}_sae_last.npz")[:, m["keep"]].tocsc()
        c, r = run.te.c.to_numpy(), run.te.r.to_numpy()
        for j in np.argsort(-np.abs(m["w"]))[:60]:
            x = np.asarray(M[:, j].todense()).ravel()
            d = x[c] - x[r]
            rows.append({"cue": q, "feature": int(m["keep"][j]), "weight": float(m["w"][j]), "active_in": float(m["fire"][m["keep"][j]]),
                         "test_pairs_winner_has_more": float((d > 0).mean()), "test_pairs_loser_has_more": float((d < 0).mean()),
                         "description": desc.get(int(m["keep"][j]), "")})
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/ask_cue_features.csv", index=False)
    for q in cues:
        say(f"-- SAE features at the last token of the {q} cue with the largest weights")
        say(T[T.cue == q].head(14).round(4).to_string(index=False, max_colwidth=70))
    finish("ask", res, scores, keys)


# ---------------------------------------------------------------- 3. the plot alone

def words_probe(run, texts, min_df=5):
    """A probe on the words and word pairs of the given texts (as in baseline_litbench_text.py). Returns story scores."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=100_000, sublinear_tf=True, dtype=np.float32)
    vec.fit(texts.iloc[run.tr_rows])
    T = vec.transform(texts).tocsr()
    diff = lambda pr: T[pr[0]] - T[pr[1]]
    flip = np.random.default_rng(SEED).random(len(run.tr[0])) < 0.5
    Dtr = sparse.diags(np.where(flip, -1.0, 1.0).astype(np.float32)) @ diff(run.tr)
    best = None
    for C in [0.03, 0.1, 0.3, 1, 3, 10]:
        m = LogisticRegression(fit_intercept=False, C=C, max_iter=2000).fit(Dtr, (~flip).astype(int))
        v = acc(np.asarray(diff(run.va) @ m.coef_[0]).ravel())
        if best is None or v > best[0]:
            best = (v, C, m.coef_[0].copy())
    vocab, order = np.array(vec.get_feature_names_out()), np.argsort(best[2])
    return np.asarray(T @ best[2]).ravel(), {"C": best[1], "inputs": int(T.shape[1]), "val_accuracy_at_this_C": best[0],
                                              "most_winning": vocab[order[-30:]][::-1].tolist(), "most_losing": vocab[order[:30]].tolist()}


def part_summary(P0, S):
    start("summary")
    assert os.path.exists(f"{UCACHE}/keys.txt"), f"{UCACHE} is missing: run src/litbench_cache.py litbench_summary first"
    keys = open(f"{UCACHE}/keys.txt").read().split()
    run = Run(keys, P0, S)
    res, scores = {"stories": run.M, "pairs_used": run.counts, "models": {}}, {}
    say(f"summary run: {run.M} stories | pairs with both stories in it: {run.counts}")

    # ---- the summaries themselves
    by_key, cut = {}, {}
    cfg = json.load(open(f"{SUMTEXT}/run_config.json"))
    for path in sorted(glob.glob(f"{SUMTEXT}/summaries_*.json")):
        z = json.load(open(path))
        by_key.update(zip(z["keys"], z["summaries"]))
        cut.update(zip(z["keys"], [k >= cfg["max_new_tokens"] for k in z["new_tokens"]]))
    texts = pd.Series([by_key.get(k, "") for k in keys])
    is_cut = np.array([cut.get(k, False) for k in keys])
    n_tok = np.load(f"{UCACHE}/n_tokens.npy")
    n_sent = texts.str.count(r"[.!?](?:\s|$|\")").to_numpy()
    res["summaries"] = {"model": cfg["model_id"], "instruction": cfg["prompt"], "missing": int((texts == "").sum()),
                        "median_tokens": float(np.median(n_tok)), "median_words": float(texts.str.split().str.len().median()),
                        "share_with_two_sentences": float((n_sent == 2).mean()), "share_cut_at_the_length_limit": float(is_cut.mean()),
                        "summary_tokens_vs_story_length": spearman(n_tok.astype(float), run.log_words)}
    say("summaries:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["summaries"].items() if k != "instruction"})

    # ---- probes on the summary's features, and what they are compared with
    org = original(run, res, scores)
    WU, DU, every = np.load(f"{UCACHE}/whole_mean.npy", mmap_mode="r"), np.load(f"{UCACHE}/dense.npy", mmap_mode="r"), np.arange(run.M)
    fire = fires(UCACHE, run.tr_rows)
    keep = np.flatnonzero(fire >= MIN_ACTIVE)
    say(f"summary: SAE features active in at least {MIN_ACTIVE:.0%} of the {len(run.tr_rows)} training summaries: {len(keep)}")
    sae = fit(run, "summary sae", rows_of(WU, every, keep), res, scores)
    fit(run, "summary dense", rows_of(DU, every), res, scores)
    np.savez_compressed(f"{OUT}/weights_summary_sae.npz", keep=keep, **sae)
    fit(run, "story length", run.log_words[:, None].astype(np.float32).copy(), res, scores, lams=[1e-6])
    fit(run, "summary length", np.log(np.maximum(n_tok, 1))[:, None].astype(np.float32), res, scores, lams=[1e-6])
    s, info = words_probe(run, texts)
    scores["summary words"] = s
    res["models"]["summary words"] = {**report(run.P, s), **info}
    r = res["models"]["summary words"]
    say(f"{'summary words':34s} inputs {info['inputs']:6d} | C {info['C']} | val {r['val']['accuracy']:.3f} | test {r['test']['accuracy']:.3f} "
        f"[{r['test']['ci95'][0]:.3f}, {r['test']['ci95'][1]:.3f}]")
    say("   words of winning summaries:", info["most_winning"][:20])
    say("   words of losing summaries:", info["most_losing"][:20])

    for a, b in [("summary sae", "story length"), ("summary sae", "summary words"), ("summary sae", "summary length"), ("summary dense", "summary sae"),
                 ("summary sae", "original sae"), ("summary dense", "original dense")]:
        show_gain(run, res, f"{a} minus {b}", a, b, scores)
    for base, extra in [("story length", "summary sae"), ("story length", "summary dense"), ("original sae", "summary sae"), ("original dense", "summary dense"),
                        ("summary words", "summary sae")]:
        show_stack(run, res, base, extra, scores)
    first_run_scores(run, res, scores, "summary sae")

    # ---- only test pairs whose two summaries end on their own; and the story probes read on the summaries
    ok = ~(is_cut[run.te.c.to_numpy()] | is_cut[run.te.r.to_numpy()])
    m = run.margin(scores["summary sae"])
    res["test_pairs_with_no_summary_cut"] = {"n": int(ok.sum()), "accuracy": acc(m[ok]),
                                             "ci95": cluster_ci(run.te.group.to_numpy()[ok], lambda i: acc(m[ok][i]))}
    say("summary sae on test pairs where neither summary was cut:", res["test_pairs_with_no_summary_cut"])
    res["other_text_form"] = {}
    for name, f in {"sae: weights from the whole story, features from the summary": lambda: read_with(org["sae"], rows_of(WU, every, org["keep"])),
                    "dense: weights from the whole story, features from the summary": lambda: read_with(org["dense"], rows_of(DU, every))}.items():
        scores[name] = f()
        res["other_text_form"][name] = run.acc_m(run.margin(scores[name]))
        say(f"{name}: test {res['other_text_form'][name]['accuracy']:.3f}")
    t = run.te_rows
    res["summary_score_vs_original_score_test_stories"] = spearman(scores["summary sae"][t], scores["original sae"][t])
    say("summary sae score against original sae score, test stories (Spearman):", round(res["summary_score_vs_original_score_test_stories"], 3))

    # ---- the SAE features of the summary with the largest weights
    desc = descriptions()
    T = pd.DataFrame([{"feature": int(keep[j]), "weight": float(sae["w"][j]), "active_in": float(fire[keep[j]]), "description": desc.get(int(keep[j]), "")}
                      for j in np.argsort(-np.abs(sae["w"]))[:80]])
    T.to_csv(f"{OUT}/summary_features.csv", index=False)
    say("-- SAE features of the summary with the largest weights")
    say(T.head(16).round(4).to_string(index=False, max_colwidth=70))

    # ---- some test pairs to read
    pick = run.te.sample(min(40, len(run.te)), random_state=SEED)
    ss = scores["summary sae"]
    pd.DataFrame({"group": pick.group.to_numpy(), "winner_summary": texts.iloc[pick.c.to_numpy()].to_numpy(), "loser_summary": texts.iloc[pick.r.to_numpy()].to_numpy(),
                  "summary_probe_picks_the_winner": ss[pick.c.to_numpy()] > ss[pick.r.to_numpy()],
                  "winner_words_in_story": np.exp(run.log_words[pick.c.to_numpy()]).round(), "loser_words_in_story": np.exp(run.log_words[pick.r.to_numpy()]).round()}
                 ).to_csv(f"{OUT}/summary_examples.csv", index=False)
    finish("summary", res, scores, keys)


if __name__ == "__main__":
    which = [a for a in sys.argv[1:] if a in ("shuffle", "ask", "summary")] or ["shuffle", "ask", "summary"]
    P0, S, info = load_pairs()
    for part in which:
        {"shuffle": part_shuffle, "ask": lambda P, S: part_ask(P, S, rebuild="rebuild" in sys.argv), "summary": part_summary}[part](P0, S)
