"""Plot summaries of films and novels: do the model's features of a summary predict the rating of the work?

    PYTHONPATH=src .venv/bin/python src/litbench_cache.py plots plots_shuffled     # once, after the download
    PYTHONPATH=src .venv/bin/python src/plots_analysis.py

notebooks/plots_colab.ipynb read the plot summaries of data/plots/ (built by src/plots_build.py) in three ways: as
written (`plain`), with the sentences in random order (`shuffled`), and followed by a cue (`ask`; activations saved at
the cue's last token, at two layers). This script asks whether the model's features of a summary predict the rating
beyond simple controls and beyond the summary's words, and whether the order of the sentences matters. Films and
novels are analysed separately.

Controls   A ridge regression of the rating on the year (a missing year is set to the training median and flagged),
           (year - 1980)^2 / 100, log votes, log words and the 40 most common genres. It is fitted on every training
           text of the table. r = rating minus its prediction: "what the controls leave". r is the main target;
           every model is also fitted to the rating itself.
Models     Ridge regressions. Weights are fitted on the training texts, the strength is chosen on the validation
           texts (highest rank correlation), and every score is from the test texts. Inputs are standardised on the
           training texts. SAE features are kept if they fire in at least 5% of the training texts.
             words                 TF-IDF of the summary's words and word pairs (min_df=5, sublinear_tf). As in
                                   data/plots/text_baselines.json, which this model has to reproduce, the TF-IDF
                                   weights are not standardised and the strengths tried are 0.3, 1, 3 and 10.
             sae, dense            SAE features (log(1 + mean activation)) and mean residual activations: of the
                                   plain text, of the shuffled text, and each model read on the other text form
             ask                   activations at layers 12 and 20: the text's mean, the text's last token, the
                                   last token of each cue
             reddit probes         the two LitBench probes of probe_litbench.py, applied unchanged to the plain text
Scores     Spearman rank correlation of prediction and target on the test texts, with 95% intervals from 1,000
           resamples of units (a film; all novels of one author). A difference between two models uses the same
           resamples for both.
Combined   Two predictions joined by a linear regression fitted on the validation texts; the gain over the first alone.
Checks     Texts the shuffle left unchanged must have the same features in both runs, and the ask run's text mean at
           layer 12 must equal the plain run's. A failed check is printed loudly; the script goes on.
Features   The 20 SAE features with the largest positive and negative weights in the plain SAE model for r.

A run that stopped early holds only its first files (test and validation texts come first). Every model uses the
texts that all runs in use hold, so all models are fitted and scored on the same texts. The script prints how many
texts of each kind and split that is, and stops if a kind has too few.

Words that can follow the second command:
    describe              fetch missing feature descriptions from Neuronpedia (needs internet access)
    film, novel           analyse only this kind
    plain shuffled ask    use only the runs named (default: every run that is there; `plain` is always needed)

Writes results/plots/: results.json, log.txt, scores.csv (one row per text: r and every model's prediction) and
top_features.csv.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.stats import rankdata

import litbench_story_level as story_level
from common import SEED, spearman
from litbench_cache import FOLDERS
from litbench_features import _chunks, load_index
from litbench_story_level import fires, rows_of
from probe_litbench import DATA, MIN_ACTIVE, RES, apply_scale, standardise

TABLE = f"{DATA}/plots"
CACHES = {"plain": f"{DATA}/cache/plots", "shuffled": f"{DATA}/cache/plots_shuffled", "ask": f"{DATA}/cache/plots_ask"}
SOURCES = {"plain": FOLDERS["plots"], "shuffled": FOLDERS["plots_shuffled"], "ask": f"{DATA}/features/plots_L12_ask"}   # the downloaded files
SENTENCES = f"{SOURCES['shuffled']}/sentences.csv"                           # which texts the shuffle changed
REDDIT, OUT = f"{RES}/litbench_probe", f"{RES}/plots"
DESCRIPTIONS = [f"{RES}/litbench_probe/descriptions.json", f"{RES}/litbench_feature_levels/descriptions.json", f"{OUT}/descriptions.json"]
KINDS, SPLITS, TARGETS = ["film", "novel"], ["test", "val", "train"], ["r", "rating"]
N_GENRES = 40                       # genre dummies among the controls
MIN_TEXTS = 100                     # a kind needs this many training, validation and test texts
N_BOOT = 1000                       # resamples behind every interval
N_TOP = 20                          # features listed per sign
STRENGTHS = np.logspace(-3, 4, 15)  # ridge strengths tried (two per factor of ten), as multiples of a scale set in ridge()
WORDS = dict(ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_features=200_000)   # } as in data/plots/text_baselines.json
WORD_STRENGTHS = [0.3, 1, 3, 10]                                                      # }


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def loud(msg):
    say("\n" + "!" * 110 + f"\n!!! {msg}\n" + "!" * 110 + "\n")


def stop(msg):
    say("\nSTOPPED: " + msg)
    sys.exit(1)


# ---------------------------------------------------------------- ridge

def ridge(X, Y, tr, va, rel=STRENGTHS, alphas=None):
    """Ridge regression with an intercept of each column of Y on X, solved exactly for every strength in a list.

    X has one row per text (32-bit floats, or a scipy sparse matrix); tr and va are slices: the training rows and the
    validation rows. The loss is |y - X w - b|^2 + alpha |w|^2 over the training rows. The strengths are `alphas`, or
    else rel * the mean squared length of a centred training row (the number of inputs, when they are standardised).
    With fewer inputs than training texts the features-by-features matrix X'X is used, else the texts-by-texts matrix
    XX' (the same solution, as in common.ridge_all); each strength then costs one Cholesky factorisation, which serves
    all targets. Sums are taken in 64-bit floats a block at a time, so X itself stays in 32 bits. For each target the
    strength with the highest rank correlation on the validation rows is kept.

    Returns one dict per target: w and b (prediction = X @ w + b), alpha, rel, val_spearman, edge ("weakest" or
    "strongest" if the kept strength is the first or the last one tried, else "") and path.
    """
    Xt, Xv, sp = X[tr], X[va], sparse.issparse(X)
    n, p = Xt.shape
    mu = np.asarray(Xt.mean(0)).ravel().astype(np.float64) if sp else Xt.mean(0, dtype=np.float64)
    ym = Y[tr].mean(0)
    Yc = Y[tr] - ym
    if sp or p >= n:                                   # texts by texts: S = XX', centred; the solution c gives w = X'c
        if sp:
            S, V = (Xt @ Xt.T).toarray().astype(np.float64), (Xv @ Xt.T).toarray().astype(np.float64)
        else:
            S, V = np.zeros((n, n)), np.zeros((Xv.shape[0], n))
            for j in range(0, p, 2048):
                B = np.ascontiguousarray(Xt[:, j:j + 2048], dtype=np.float64)
                S += B @ B.T
                V += np.ascontiguousarray(Xv[:, j:j + 2048], dtype=np.float64) @ B.T
        rm, tm = S.mean(0), S.mean()                   # centring S is the same as centring X on the training rows
        S -= rm[:, None]
        S -= rm[None, :]
        S += tm
        V -= V.mean(1, keepdims=True) + rm[None, :] - tm
        R, weights = Yc, lambda c: Xt.T @ c.astype(Xt.dtype)
    else:                                              # features by features: S = X'X, centred; the solution is w
        S, R = np.zeros((p, p)), np.zeros((p, Y.shape[1]))
        for i in range(0, n, 1024):
            B = Xt[i:i + 1024].astype(np.float64)
            S += B.T @ B
            R += B.T @ Yc[i:i + 1024]
        S -= n * np.outer(mu, mu)
        V, weights = Xv.astype(np.float64) - mu, lambda c: c
    diag = S.diagonal().copy()
    scale = diag.sum() / n if diag.sum() > 0 else 1.0
    alphas = np.asarray(rel) * scale if alphas is None else np.asarray(alphas, float)
    sols, rho = [], np.full((len(alphas), Y.shape[1]), np.nan)
    for k, a in enumerate(alphas):
        A = np.array(S.T, order="F")                   # S is symmetric; LAPACK then works in place on this copy
        np.fill_diagonal(A, diag + a)
        sols.append(linalg.cho_solve(linalg.cho_factor(A, lower=True, overwrite_a=True, check_finite=False), R, check_finite=False))
        del A
        P = V @ sols[-1]                               # [validation rows, targets]; the intercept does not change a rank
        rho[k] = [spearman(P[:, t], Y[va, t]) for t in range(Y.shape[1])]
    out = []
    for t in range(Y.shape[1]):
        k = len(alphas) - 1 if np.isnan(rho[:, t]).all() else int(np.nanargmax(rho[:, t]))
        w = np.asarray(weights(sols[k][:, t]), np.float64).ravel()
        out.append(dict(w=w, b=float(ym[t] - mu @ w), alpha=float(alphas[k]), rel=float(alphas[k] / scale), val_spearman=float(rho[k, t]),
                        edge="" if len(alphas) == 1 else {0: "weakest", len(alphas) - 1: "strongest"}.get(k, ""),
                        path=[[float(a), round(float(v), 4)] for a, v in zip(alphas, rho[:, t])]))
    return out


def predict(X, f):
    return np.asarray(X @ f["w"].astype(X.dtype), np.float64).ravel() + f["b"]


# ---------------------------------------------------------------- scores

def fast_spearman(a, b):
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else float("nan")


def ci(v):
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan"), float("nan")]


class Boot:
    """Resamples of the test texts: whole units are drawn with replacement (as common.cluster_ci), once for all models."""

    def __init__(self, units, n_boot=N_BOOT, seed=SEED):
        _, inv = np.unique(np.asarray(units), return_inverse=True)
        members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
        rng = np.random.default_rng(seed)
        self.n_units = len(members)
        self.idx = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(n_boot)]

    def values(self, pred, y):
        """The rank correlation of pred and y in every resample."""
        return np.array([fast_spearman(pred[i], y[i]) for i in self.idx])


# ---------------------------------------------------------------- the table and the runs

def load_table():
    M = pd.read_csv(f"{TABLE}/plots_meta.csv", dtype={"key": str, "creator": str})
    assert M.key.is_unique, "plots_meta.csv names a text twice"
    M["creator"], M["genres"] = M.creator.fillna(""), M.genres.fillna("")
    return M


def saved_keys(name):
    """The texts in the downloaded files of a run, in order; None if there are no files."""
    if not _chunks(SOURCES[name]):
        return None
    return load_index(SOURCES[name]).drop_duplicates("key").sort_values(["chunk", "position"]).key.tolist()


def ask_cache():
    """Unpack the downloaded ask files into data/cache/plots_ask with build_ask_cache() of litbench_story_level.py,
    unless that folder already holds exactly the texts of the files."""
    keys, path = saved_keys("ask"), f"{CACHES['ask']}/keys.txt"
    if keys is None or (os.path.exists(path) and open(path).read().split() == keys):
        return
    say(f"unpacking {SOURCES['ask']} ({len(keys):,} texts) into {CACHES['ask']}")
    old = story_level.ASK_SRC, story_level.ACACHE
    story_level.ASK_SRC, story_level.ACACHE = SOURCES["ask"], CACHES["ask"]      # for this call only; the file is not changed
    try:
        story_level.build_ask_cache()
    finally:
        story_level.ASK_SRC, story_level.ACACHE = old


def find_runs(M, want):
    """For every run that is there: the row of its cache that holds each text of the table (-1: not in the run)."""
    at, runs = pd.Series(np.arange(len(M)), index=M.key), {}
    for name in want:
        if name == "ask":
            ask_cache()
        path = f"{CACHES[name]}/keys.txt"
        if not os.path.exists(path):
            continue
        keys = open(path).read().split()
        pos = at.reindex(keys).to_numpy()
        if np.isnan(pos).any() or len(set(keys)) != len(keys):
            stop(f"{CACHES[name]} does not fit {TABLE}/plots_meta.csv: {int(np.isnan(pos).sum()):,} of its {len(keys):,} texts are not in "
                 "the table, or a text comes twice. It was made from another table.")
        saved = saved_keys(name)
        if saved is not None and saved != keys:
            loud(f"{CACHES[name]} holds {len(keys):,} texts but the downloaded files in {SOURCES[name]} hold {len(saved):,}.\n"
                 "!!! The unpacked copy is out of date. Run again: PYTHONPATH=src .venv/bin/python src/litbench_cache.py plots plots_shuffled")
        row = np.full(len(M), -1)
        row[pos.astype(int)] = np.arange(len(keys))
        runs[name] = row
    return runs


def count(M, mask):
    return {k: {s: int((mask & (M.kind == k) & (M.split == s)).sum()) for s in SPLITS} for k in KINDS}


# ---------------------------------------------------------------- checks

def cosine(a, b):
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)


def verdict(name, chk, message):
    if chk["status"] == "pass":
        say(f"CHECK PASSED, {name}:", chk)
    else:
        loud(f"CHECK {'FAILED' if chk['status'] == 'FAIL' else 'NOT DONE'}, {name}: {message}\n!!! {chk}")
    return chk


def check_shuffle(M, runs):
    """Texts that the shuffle left unchanged must have the same features in the plain and the shuffled run."""
    name = "texts the shuffle left unchanged"
    if not os.path.exists(SENTENCES):
        return verdict(name, {"status": "not done", "reason": f"{SENTENCES} is missing"}, "the file that says which texts changed is missing.")
    sent = pd.read_csv(SENTENCES, dtype={"key": str}).drop_duplicates("key").set_index("key").reindex(M.key)
    same = (sent.changed.astype(str) == "False").to_numpy()
    j = np.flatnonzero(same & (runs["plain"] >= 0) & (runs["shuffled"] >= 0))
    chk = {"texts_unchanged_in_the_table": int(same.sum()), "of_them_in_both_runs": int(len(j)),
           "by_kind": {k: int((M.kind.to_numpy()[j] == k).sum()) for k in KINDS}}
    if not len(j):
        return verdict(name, {**chk, "status": "not done"}, "no text that the shuffle left unchanged is in both runs, so there is nothing to compare.")
    a, b = runs["plain"][j], runs["shuffled"][j]
    L = lambda run, f: np.load(f"{CACHES[run]}/{f}.npy", mmap_mode="r")
    x, y = rows_of(L("shuffled", "whole_mean"), b), rows_of(L("plain", "whole_mean"), a)
    off = (np.abs(x - y) > 2e-3 * np.abs(y) + 1e-3).mean(1)        # allows for the rounding of 16-bit floats
    cos = cosine(rows_of(L("shuffled", "dense"), b), rows_of(L("plain", "dense"), a))
    tok = L("plain", "n_tokens")[a] == L("shuffled", "n_tokens")[b]
    chk.update(texts_with_equal_token_counts=int(tok.sum()), share_of_sae_values_that_differ=float(off.mean()),
               lowest_cosine_of_dense=float(cos.min()), texts_that_differ=int(((off >= 1e-3) | (cos <= 0.999) | ~tok).sum()))
    ok = chk["texts_that_differ"] == 0
    return verdict(name, {**chk, "status": "pass" if ok else "FAIL"},
                   "they do not have the same features in the plain and the shuffled run. Read every shuffled result with care.")


def check_ask(M, runs):
    """The ask run's mean over the text at the first layer must equal the plain run's `dense`."""
    name = "text mean of the ask run against the plain run"
    j = np.flatnonzero((runs["plain"] >= 0) & (runs["ask"] >= 0))
    chk = {"texts_in_both_runs": int(len(j)), "by_kind": {k: int((M.kind.to_numpy()[j] == k).sum()) for k in KINDS}}
    if not len(j):
        return verdict(name, {**chk, "status": "not done"}, "the two runs share no text.")
    a, b = runs["ask"][j], runs["plain"][j]
    L = lambda run, f: np.load(f"{CACHES[run]}/{f}.npy", mmap_mode="r")
    sm, dn, cos, off = L("ask", "story_mean"), L("plain", "dense"), [], []
    for i in range(0, len(j), 2048):
        x, y = np.array(sm[a[i:i + 2048], 0], np.float32), np.array(dn[b[i:i + 2048]], np.float32)
        cos.append(cosine(x, y))
        off.append((np.abs(x - y) > 2e-3 * np.abs(y) + 1e-3).mean(1))
    cos, tok = np.concatenate(cos), L("ask", "n_tokens")[a] == L("plain", "n_tokens")[b]
    chk.update(texts_with_equal_token_counts=int(tok.sum()), lowest_cosine=float(cos.min()), median_cosine=float(np.median(cos)),
               texts_with_cosine_not_above_0_999=int((cos <= 0.999).sum()), share_of_values_that_differ=float(np.concatenate(off).mean()))
    ok = tok.all() and cos.min() > 0.999
    return verdict(name, {**chk, "status": "pass" if ok else "FAIL"},
                   "the ask run did not read the texts as the plain run did. Read every ask result with care.")


# ---------------------------------------------------------------- controls

def control_inputs(D, tr):
    """The controls of every row of D as standardised columns; the median year, the genres and the scales come from the rows `tr`."""
    year = D.year.to_numpy(float)
    missing = np.isnan(year)
    year = np.where(missing, np.nanmedian(year[tr]) if (~missing[tr]).any() else 1980.0, year)
    genres = D.genres.str.split("|")
    n = pd.Series([g for row in genres.iloc[tr] for g in row if g]).value_counts()
    top = n.sort_index().sort_values(ascending=False, kind="stable").index[:N_GENRES].tolist()     # equal counts: by name
    cols = {"year": year, "year_missing": missing.astype(float), "(year-1980)^2/100": (year - 1980) ** 2 / 100,
            "log_votes": np.log(D.votes.to_numpy(float)), "log_words": np.log(D.words.to_numpy(float))}
    cols.update({f"genre: {g}": genres.map(lambda row, g=g: g in row).to_numpy(float) for g in top})
    C = np.column_stack(list(cols.values()))
    mu, sd = C[tr].mean(0), C[tr].std(0)
    sd[sd < 1e-9] = 1.0
    return ((C - mu) / sd).astype(np.float32), list(cols)


def fit_controls(T, res):
    """The controls model of one kind, on every text of the table. T: the rows of the kind; test, validation, training."""
    n = [int((T.split == s).sum()) for s in SPLITS]
    va, tr = slice(n[0], n[0] + n[1]), slice(n[0] + n[1], len(T))
    C, cols = control_inputs(T, tr)
    rating = T.rating.to_numpy(float)
    f = ridge(C, rating[:, None], tr, va)[0]
    pc = predict(C, f)
    res["controls"] = {"inputs": cols, "n_train": n[2], "n_val": n[1], "alpha": f["alpha"], "rel": f["rel"], "edge": f["edge"],
                       "val_spearman": f["val_spearman"], "path": f["path"],
                       "sd_of_rating_train": float(rating[tr].std()), "sd_of_r_train": float((rating - pc)[tr].std())}
    say(f"controls: {len(cols)} inputs (year, year missing, (year-1980)^2/100, log votes, log words, {len(cols) - 5} genres), fitted on the "
        f"{n[2]:,} training texts of the table, strength chosen on its {n[1]:,} validation texts (val {f['val_spearman']:+.3f}, alpha {f['alpha']:.3g}). "
        f"SD over the training texts: rating {rating[tr].std():.3f}, r {(rating - pc)[tr].std():.3f}")
    return pc


# ---------------------------------------------------------------- one kind

class Kind:
    """The texts of one kind that every run in use holds: test texts first, then validation, then training texts."""

    def __init__(self, kind, D, res):
        self.kind, self.D, self.res = kind, D, res
        n = {s: int((D.split == s).sum()) for s in SPLITS}
        self.n, self.N = n, len(D)
        self.te, self.va, self.tr = slice(0, n["test"]), slice(n["test"], n["test"] + n["val"]), slice(n["test"] + n["val"], len(D))
        assert (D.split.to_numpy() == np.repeat(SPLITS, [n[s] for s in SPLITS])).all()
        self.y = {"r": D.r.to_numpy(float), "rating": D.rating.to_numpy(float)}
        self.Y = np.column_stack([self.y[t] for t in TARGETS])
        unit = D.creator.where(D.creator != "", D.key).to_numpy() if kind == "novel" else D.key.to_numpy()
        self.boot = Boot(unit[self.te])
        self.counts = {"n_train": n["train"], "n_val": n["val"], "n_test": n["test"], "n_test_units": self.boot.n_units}
        self.pred, self.rho, self.bv = {}, {}, {}       # per model and target: predictions, test Spearman, its resamples
        res.update(texts=self.counts, models={}, comparisons={}, combined={})

    def score(self, name, t, p):
        """Rank correlation of the predictions p with target t on the test texts, and its interval."""
        self.rho[name, t] = spearman(p[self.te], self.y[t][self.te])
        self.bv[name, t] = self.boot.values(p[self.te], self.y[t][self.te])
        return {"test_spearman": self.rho[name, t], "ci95": ci(self.bv[name, t])}

    def add(self, name, preds, fits=None, **info):
        """Record a model. preds[target] is its prediction for every text; `fits` comes with a ridge model of ours."""
        self.pred[name] = preds
        row = {**info, **({"n_test": self.n["test"], "n_test_units": self.boot.n_units} if fits is None else self.counts)}
        for t in preds:
            row[t] = self.score(name, t, preds[t])
            if fits:
                row[t].update({k: fits[TARGETS.index(t)][k] for k in ["val_spearman", "alpha", "rel", "edge", "path"]})
        self.res["models"][name] = row
        line = " | ".join(f"test {t} {row[t]['test_spearman']:+.3f} [{row[t]['ci95'][0]:+.3f}, {row[t]['ci95'][1]:+.3f}]" for t in preds)
        if fits:
            line += " | val " + ", ".join(f"{t} {f['val_spearman']:+.3f}" for t, f in zip(TARGETS, fits))
            line += " | alpha " + ", ".join(f"{t} {f['alpha']:.3g}" + (f" ({f['edge']} tried)" if f["edge"] else "") for t, f in zip(TARGETS, fits))
        say(f"{name:36s} {info.get('inputs', 0):7,d} inputs | {line} | {self.n['test']:,} test texts")

    def fit(self, name, X, scale=True, alphas=None, **info):
        """Fit a ridge model on inputs X (one row per text; standardised in place) for each target, and record it."""
        t0 = time.time()
        mu, sd = standardise(X, np.arange(self.tr.start, self.tr.stop)) if scale else (None, None)
        fits = ridge(X, self.Y, self.tr, self.va, alphas=alphas)
        self.add(name, {t: predict(X, f) for t, f in zip(TARGETS, fits)}, fits, inputs=int(X.shape[1]), seconds=round(time.time() - t0, 1), **info)
        return dict(mu=mu, sd=sd, fits=fits)

    def read(self, name, model, X):
        """Record what a fitted model predicts from other inputs X (changed in place). Nothing is fitted."""
        apply_scale(X, model["mu"], model["sd"])
        self.add(name, {t: predict(X, f) for t, f in zip(TARGETS, model["fits"])}, inputs=int(X.shape[1]), note="no fitting: a model read on other inputs")

    def compare(self, a, b):
        """Test rank correlation of model a minus that of model b, with an interval from the same resamples."""
        if a not in self.pred or b not in self.pred:
            return
        label, row = f"{a} minus {b}", {"first": a, "second": b, "n_test": self.n["test"], "n_test_units": self.boot.n_units}
        for t in TARGETS:
            row[t] = {"difference": self.rho[a, t] - self.rho[b, t], "ci95": ci(self.bv[a, t] - self.bv[b, t])}
        self.res["comparisons"][label] = row
        say(f"{label:58s} " + " | ".join(f"{t} {row[t]['difference']:+.3f} [{row[t]['ci95'][0]:+.3f}, {row[t]['ci95'][1]:+.3f}]" for t in TARGETS)
            + f" | {self.n['test']:,} test texts")

    def combine(self, a, b):
        """Does model b add to model a? A linear regression of the target on the two predictions, fitted on the
        validation texts, is scored on the test texts. The strengths of a and b were chosen on the same validation
        texts, so read a small gain with care."""
        if a not in self.pred or b not in self.pred:
            return
        name, preds = f"{a} + {b}", {}
        row = {"first": a, "second": b, "n_val": self.n["val"], "n_test": self.n["test"], "n_test_units": self.boot.n_units}
        for t in TARGETS:
            Z = np.column_stack([np.ones(self.N), self.pred[a][t], self.pred[b][t]])
            c = np.linalg.lstsq(Z[self.va], self.y[t][self.va], rcond=None)[0]
            preds[t] = Z @ c
            row[t] = {**self.score(name, t, preds[t]), "weights": {"intercept": float(c[0]), a: float(c[1]), b: float(c[2])},
                      "first_alone": self.rho[a, t], "gain_over_first_alone": self.rho[name, t] - self.rho[a, t],
                      "gain_ci95": ci(self.bv[name, t] - self.bv[a, t])}
        self.pred[name] = preds
        self.res["combined"][name] = row
        say(f"{name:36s} " + " | ".join(
            f"test {t} {row[t]['test_spearman']:+.3f}, gain over the first alone {row[t]['gain_over_first_alone']:+.3f} "
            f"[{row[t]['gain_ci95'][0]:+.3f}, {row[t]['gain_ci95'][1]:+.3f}], weights {row[t]['weights'][a]:.2f} and {row[t]['weights'][b]:.2f}" for t in TARGETS)
            + f" | weights from {self.n['val']:,} validation texts, {self.n['test']:,} test texts")


def sae_inputs(run, rows, keep):
    return rows_of(np.load(f"{CACHES[run]}/whole_mean.npy", mmap_mode="r"), rows, keep)


def dense_inputs(run, rows):
    return rows_of(np.load(f"{CACHES[run]}/dense.npy", mmap_mode="r"), rows)


def top_features(K, X, model, keep, fire, desc):
    """The SAE features with the largest positive and negative weights for r, each with its own rank correlation with r."""
    w, rows = model["fits"][0]["w"], []
    order = np.argsort(-w)
    for side, js in [("positive", order[:N_TOP]), ("negative", order[::-1][:N_TOP])]:
        for rank, j in enumerate(js, 1):
            if (w[j] > 0) == (side == "positive"):          # there can be fewer than N_TOP weights of one sign
                rows.append({"kind": K.kind, "weight_is": side, "rank": rank, "feature": int(keep[j]), "weight": float(w[j]),
                             "fires_in_share_of_training_texts": float(fire[keep[j]]),
                             "own_spearman_with_r_test": spearman(X[K.te, j], K.y["r"][K.te]), "n_train": K.n["train"], "n_test": K.n["test"],
                             "description": desc.get(int(keep[j]), "")})
    return rows


def baseline_check(K, res):
    """The controls and the words model against data/plots/text_baselines.json, which was made from all texts of the table."""
    path = f"{TABLE}/text_baselines.json"
    if not os.path.exists(path):
        return
    ref, m = json.load(open(path))[K.kind], res["models"]
    both = K.D.controls.to_numpy() + K.pred["words"]["r"]              # the controls' prediction plus the words' prediction of r
    mine = {"controls_only": m["controls"]["rating"]["test_spearman"], "words_only": m["words"]["rating"]["test_spearman"],
            "words_on_what_controls_leave": m["words"]["r"]["test_spearman"],
            "controls_plus_words": spearman(both[K.te], K.y["rating"][K.te])}
    full = K.n["train"] == ref["n_train"] and K.n["test"] == ref["n_test"]
    rows = {k: {"text_baselines.json": ref[k][0], "this_run": v, "difference": v - ref[k][0]} for k, v in mine.items()}
    worst = max(abs(x["difference"]) for x in rows.values())
    res["words_baseline_check"] = {"n_train": K.n["train"], "n_test": K.n["test"], "n_train_in_file": ref["n_train"], "n_test_in_file": ref["n_test"],
                                   "numbers": rows, "largest_difference": worst, "status": ("pass" if worst <= 0.01 else "FAIL") if full else "not comparable"}
    line = " | ".join(f"{k} {x['this_run']:.3f} (file {x['text_baselines.json']:.3f}, {x['difference']:+.3f})" for k, x in rows.items())
    if not full:
        say(f"words baseline: cannot be compared with text_baselines.json, which used {ref['n_train']:,} training and {ref['n_test']:,} test texts "
            f"(here {K.n['train']:,} and {K.n['test']:,}). {line}")
    elif worst <= 0.01:
        say(f"CHECK PASSED, words baseline: text_baselines.json is reproduced to within 0.01 on the same {K.n['train']:,} training and {K.n['test']:,} test texts: {line}")
    else:
        loud(f"CHECK FAILED, words baseline: it differs from text_baselines.json by up to {worst:.3f} (more than 0.01), on the same "
             f"{K.n['train']:,} training and {K.n['test']:,} test texts.\n!!! {line}")


def analyse(kind, M, runs, used, texts, res, desc):
    from sklearn.feature_extraction.text import TfidfVectorizer
    say(f"\n======== {kind}s")
    T = M[M.kind == kind]
    T = T.iloc[np.argsort(T.split.map({s: i for i, s in enumerate(SPLITS)}).to_numpy(), kind="stable")].copy()
    T["controls"] = fit_controls(T, res)
    T["r"] = T.rating - T.controls
    D = T[used[T.index.to_numpy()]]
    at = {name: row[D.index.to_numpy()] for name, row in runs.items()}       # rows of each run's cache, in the order of D
    K = Kind(kind, D.reset_index(drop=True), res)
    D, tr_rows = K.D, np.arange(K.tr.start, K.tr.stop)
    say(f"every model below is fitted on {K.n['train']:,} training texts, its strength is chosen on {K.n['val']:,} validation texts, and it is scored on "
        f"{K.n['test']:,} test texts ({K.boot.n_units:,} {'authors' if kind == 'novel' else 'films'} are resampled for the intervals).\n"
        "Numbers are Spearman rank correlations with 95% intervals; r is what the controls leave of the rating.")
    K.add("controls", {"rating": D.controls.to_numpy()}, inputs=len(res["controls"]["inputs"]), note="fitted on every training text of the table")

    # ---- the summary's words
    tx = texts.reindex(D.key)
    assert tx.notna().all(), "plots.parquet lacks texts of plots_meta.csv"
    vec = TfidfVectorizer(dtype=np.float32, **WORDS).fit(tx.iloc[K.tr])
    words = K.fit("words", vec.transform(tx).tocsr(), scale=False, alphas=WORD_STRENGTHS)
    vocab, order = np.array(vec.get_feature_names_out()), np.argsort(words["fits"][0]["w"])
    res["models"]["words"].update(words_for_higher_r=vocab[order[-30:]][::-1].tolist(), words_for_lower_r=vocab[order[:30]].tolist())
    say("   words for a higher r:", ", ".join(vocab[order[-15:]][::-1]), "\n   words for a lower r:", ", ".join(vocab[order[:15]]))
    del tx, vec, vocab, words
    baseline_check(K, res)

    # ---- SAE features and dense activations of the plain text
    fire = fires(CACHES["plain"], at["plain"][tr_rows])
    keep = np.flatnonzero(fire >= MIN_ACTIVE)
    say(f"plain: SAE features that fire in at least {MIN_ACTIVE:.0%} of the {K.n['train']:,} training texts: {len(keep):,} of {len(fire):,}")
    res["sae_features_kept"] = {"plain": int(len(keep))}
    X = sae_inputs("plain", at["plain"], keep)
    sae = K.fit("sae plain", X)
    res["top_features"] = top_features(K, X, sae, keep, fire, desc)
    del X
    dense = K.fit("dense plain", dense_inputs("plain", at["plain"]))
    K.compare("sae plain", "words")
    K.combine("words", "sae plain")
    K.combine("words", "dense plain")

    # ---- the two LitBench probes, unchanged
    for name, fname, get in [("reddit sae probe", "weights_sae_mean.npz", lambda W: sae_inputs("plain", at["plain"], W["keep"])),
                             ("reddit dense probe", "weights_dense.npz", lambda W: dense_inputs("plain", at["plain"]))]:
        if not os.path.exists(f"{REDDIT}/{fname}"):
            say(f"{name}: left out, {REDDIT}/{fname} is missing")
            continue
        W = np.load(f"{REDDIT}/{fname}")
        X = get(W)
        apply_scale(X, W["mu"], W["sd"])
        s = (X @ W["w"].astype(np.float32)).astype(np.float64)
        del X
        K.add(name, {"r": s, "rating": s}, inputs=int(len(W["w"])), note="no fitting: trained on Reddit stories, one score for both targets")

    # ---- the shuffled text
    if "shuffled" in runs:
        fire_s = fires(CACHES["shuffled"], at["shuffled"][tr_rows])
        keep_s = np.flatnonzero(fire_s >= MIN_ACTIVE)
        say(f"shuffled: SAE features that fire in at least {MIN_ACTIVE:.0%} of the {K.n['train']:,} training texts: {len(keep_s):,} "
            f"({len(np.intersect1d(keep, keep_s)):,} of them are also kept in the plain text)")
        res["sae_features_kept"]["shuffled"] = int(len(keep_s))
        sae_s = K.fit("sae shuffled", sae_inputs("shuffled", at["shuffled"], keep_s))
        dense_s = K.fit("dense shuffled", dense_inputs("shuffled", at["shuffled"]))
        K.compare("sae shuffled", "sae plain")
        K.compare("dense shuffled", "dense plain")
        K.read("sae: plain weights, shuffled text", sae, sae_inputs("shuffled", at["shuffled"], keep))
        K.read("sae: shuffled weights, plain text", sae_s, sae_inputs("plain", at["plain"], keep_s))
        K.read("dense: plain weights, shuffled text", dense, dense_inputs("shuffled", at["shuffled"]))
        K.read("dense: shuffled weights, plain text", dense_s, dense_inputs("plain", at["plain"]))
        del sae_s, dense_s

    # ---- ask: one model per read-out and layer
    if "ask" in runs:
        meta = json.load(open(f"{CACHES['ask']}/meta.json"))
        layers, cues = meta["layers"], meta["cues"]
        res["ask"] = {"layers": layers, "cues": cues}
        say(f"ask run: layers {layers}, cues {cues}")
        outs = [("story_mean", "text mean"), ("story_last", "text's last token")] + [(f"{q}_last", f"{q} cue") for q in cues]
        for arr, what in outs:
            A = np.load(f"{CACHES['ask']}/{arr}.npy", mmap_mode="r")
            for li, layer in enumerate(layers):
                X = np.empty((K.N, A.shape[2]), np.float32)
                for i in range(0, K.N, 2048):
                    X[i:i + 2048] = A[at["ask"][i:i + 2048], li]
                K.fit(f"{what}, layer {layer}", X)
            del A, X
        for layer in layers:
            for q in cues:
                K.compare(f"{q} cue, layer {layer}", f"text mean, layer {layer}")
            for q, q2 in itertools.combinations(sorted(cues), 2):               # in name order: plot cue minus review cue
                K.compare(f"{q} cue, layer {layer}", f"{q2} cue, layer {layer}")
        for _, what in outs:
            K.compare(f"{what}, layer {layers[-1]}", f"{what}, layer {layers[0]}")
        for layer in layers:
            K.combine("sae plain", f"review cue, layer {layer}")
    return K


# ---------------------------------------------------------------- feature descriptions

def load_descriptions():
    """Feature number -> description, from the files of earlier work and from this script's own file."""
    desc = {}
    for path in DESCRIPTIONS:
        if os.path.exists(path):
            for k, v in json.load(open(path)).items():
                text = " ".join(str(v["description"] if isinstance(v, dict) else v).split())
                if text and not text.startswith("(no answer"):
                    desc.setdefault(int(k), text)
    return desc


def fetch_descriptions(features, desc):
    """Ask Neuronpedia for the features that have no description yet; answers are kept in results/plots/descriptions.json."""
    from litbench_top_features import compact, fetch
    path = DESCRIPTIONS[-1]
    own = json.load(open(path)) if os.path.exists(path) else {}
    todo, failed, in_a_row = [f for f in dict.fromkeys(features) if f not in desc], 0, 0
    say(f"\ndescribe: {len(todo)} of the listed features have no description yet; asking Neuronpedia")
    for fid in todo:
        rec = fetch(fid)
        if rec is None:
            failed, in_a_row = failed + 1, in_a_row + 1
            if in_a_row == 3:
                say("describe: no answer from Neuronpedia three times in a row; giving up (is there internet access?)")
                break
            continue
        in_a_row, own[str(fid)] = 0, compact(rec)
        text = " ".join(own[str(fid)]["description"].split())
        if text:
            desc[fid] = text
        time.sleep(0.15)
    json.dump(own, open(path, "w"), ensure_ascii=False, indent=0)
    say(f"describe: {sum(f in desc for f in todo)} descriptions added, {failed} features without an answer -> {path}")


# ---------------------------------------------------------------- run

def main():
    args = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log.txt", "w").close()
    bad = [a for a in args if a not in KINDS + list(CACHES) + ["describe"]]
    if bad:
        stop(f"unknown word {bad}. Words that can be used: describe | film novel | plain shuffled ask")
    kinds = [k for k in KINDS if k in args] or KINDS
    named = [r for r in CACHES if r in args]
    t_start = time.time()
    M = load_table()
    runs = find_runs(M, named or list(CACHES))
    for r in named:
        if r not in runs:
            stop(f"the run `{r}` was named but {CACHES[r]}/keys.txt is missing.")
    if "plain" not in runs:
        stop("the plain run is always needed" + (", and it was not among the runs named." if named else
             f", and {CACHES['plain']}/keys.txt is missing. After the download, run: PYTHONPATH=src .venv/bin/python src/litbench_cache.py plots plots_shuffled"))

    # ---- which texts are there
    used = np.ones(len(M), bool)
    for row in runs.values():
        used &= row >= 0
    tab = {"table": count(M, np.ones(len(M), bool)), **{name: count(M, row >= 0) for name, row in runs.items()}, "in all runs used": count(M, used)}
    say("texts (test / validation / training):")
    for name, c in tab.items():
        say(f"  {name:16s}" + "".join(f" | {k}s " + " / ".join(f"{c[k][s]:,}" for s in SPLITS).rjust(21) for k in KINDS)
            + f" | all {sum(sum(c[k].values()) for k in KINDS):,}")
    sizes = {name: int((row >= 0).sum()) for name, row in runs.items()}
    for name in CACHES:
        if name not in runs and not named:
            loud(f"the run `{name}` is not there (no {CACHES[name]}/keys.txt" + (f" and no files in {SOURCES['ask']}" if name == "ask" else "")
                 + "). Everything that needs it is left out.")
    if len(set(sizes.values())) > 1:
        loud(f"the runs do not hold the same number of texts: {sizes}. Every model uses only the {int(used.sum()):,} texts that all of them hold.\n"
             "!!! To leave a run out, name the runs to use, for example: PYTHONPATH=src .venv/bin/python src/plots_analysis.py plain shuffled")
    elif sizes["plain"] < len(M):
        say(f"NOTE: the runs hold {sizes['plain']:,} of the {len(M):,} texts of the table (a run that stopped early). All results are from these texts.")
    short = {k: tab["in all runs used"][k] for k in kinds if min(tab["in all runs used"][k].values()) < MIN_TEXTS}
    if short:
        least, others, uneven = min(sizes, key=sizes.get), [k for k in kinds if k not in short], len(set(sizes.values())) > 1
        stop("too few texts to fit and test a model for " + " and for ".join(
                 f"{k}s ({c['train']:,} training, {c['val']:,} validation and {c['test']:,} test texts are in all runs used)" for k, c in short.items())
             + f". At least {MIN_TEXTS} of each are needed. Nothing was fitted.\n"
             + (f"The run with the fewest texts is `{least}`: {sizes[least]:,} of the {len(M):,} texts of the table.\n" if uneven else
                f"Every run in use holds {sizes[least]:,} of the {len(M):,} texts of the table.\n")
             + "Ways on: finish the Colab run, download it and unpack it again"
             + (f"; or leave `{least}` out by naming the runs to use (for example `plain shuffled`)" if uneven and least != "plain" else "")
             + (f"; or analyse only the {others[0]}s by adding the word `{others[0]}`." if others else "."))

    res = {"texts": tab, "runs_used": list(runs), "kinds": kinds, "seed": SEED, "resamples": N_BOOT, "checks": {}}
    say("")
    if "shuffled" in runs:
        res["checks"]["shuffle"] = check_shuffle(M, runs)
    if "ask" in runs:
        res["checks"]["ask"] = check_ask(M, runs)

    # ---- the analysis, one kind at a time
    texts = pd.read_parquet(f"{TABLE}/plots.parquet", columns=["key", "text"]).set_index("key").text
    desc, done = load_descriptions(), {}
    for kind in kinds:
        t0 = time.time()
        res[kind] = {}
        done[kind] = analyse(kind, M, runs, used, texts, res[kind], desc)
        res[kind]["seconds"] = round(time.time() - t0)
        say(f"{kind}s done in {time.time() - t0:.0f}s")
    del texts

    # ---- features
    top = pd.DataFrame([row for kind in kinds for row in res[kind]["top_features"]])
    if "describe" in args:
        fetch_descriptions(top.feature.tolist(), desc)
        top["description"] = top.feature.map(desc).fillna("")
        for kind in kinds:
            res[kind]["top_features"] = top[top.kind == kind].to_dict("records")
    top.to_csv(f"{OUT}/top_features.csv", index=False)
    for kind in kinds:
        say(f"\n-- {kind}s: SAE features with the largest weights in the plain SAE model for r (fitted on {done[kind].n['train']:,} training texts; "
            f"a feature's own rank correlation with r is from {done[kind].n['test']:,} test texts)")
        say(top[top.kind == kind].drop(columns=["kind", "n_train", "n_test"]).to_string(index=False, max_colwidth=70, float_format=lambda v: f"{v:.3g}"))
    say(f"descriptions are known for {int((top.description != '').sum())} of the {len(top)} listed features"
        + ("" if "describe" in args else "; add the word `describe` to fetch the others from Neuronpedia"))

    # ---- files
    frames = []
    for kind in kinds:
        F = done[kind].D[["key", "kind", "split", "rating", "r"]].copy()
        for name, preds in done[kind].pred.items():
            if len(preds) == 1 or preds["r"] is preds["rating"]:
                F[name] = next(iter(preds.values()))                 # one prediction: the controls, a Reddit probe
            else:
                F[name], F[f"{name} [fitted to the rating]"] = preds["r"], preds["rating"]
        frames.append(F)
    pd.concat(frames, ignore_index=True).to_csv(f"{OUT}/scores.csv", index=False, float_format="%.6g")
    res["seconds"] = round(time.time() - t_start)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))

    # ---- last lines: the checks again
    say("\n======== checks")
    status = {f"check, {name}": chk["status"] for name, chk in res["checks"].items()}
    status.update({f"check, words baseline of {k}s against text_baselines.json": res[k]["words_baseline_check"]["status"]
                   for k in kinds if "words_baseline_check" in res[k]})
    for name, s in status.items():
        say(f"{name}: {s}")
    if "FAIL" in status.values():
        loud(f"{sum(s == 'FAIL' for s in status.values())} CHECK(S) FAILED: " + "; ".join(n for n, s in status.items() if s == "FAIL") + ". See above.")
    say(f"wrote {OUT}/results.json, scores.csv, top_features.csv, log.txt ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
