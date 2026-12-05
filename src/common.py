"""Shared text features and statistics for the baselines."""
import os
import re
from multiprocessing import get_context

import numpy as np
import pandas as pd
import textstat
from scipy.stats import spearmanr
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

SEED = 230
FEATURES = ["log_words", "sentiment", "readability"]
_SENT = re.compile(r"(?<=[.!?])\s+")
_analyzer = None


def _one(text):
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    words = len(text.split())
    sents = [s for s in _SENT.split(text) if s.strip()][:400] or [text]
    sentiment = float(np.mean([_analyzer.polarity_scores(s[:2000])["compound"] for s in sents]))
    # Short or malformed text can give extreme scores, so readability is clipped.
    readability = float(np.clip(textstat.flesch_reading_ease(text), -50, 130))
    return np.log1p(words), sentiment, readability, words


def text_features(texts, cache):
    """Return a DataFrame indexed by text, caching results on disk."""
    texts = pd.Series(pd.unique(pd.Series(list(texts))))
    if os.path.exists(cache):
        df = pd.read_parquet(cache)
        if set(texts) <= set(df["text"]):
            return df.set_index("text")
    # Fork lets these scripts stay flat, with no __main__ guard.
    with get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = pool.map(_one, texts.tolist(), chunksize=200)
    df = pd.DataFrame(rows, columns=FEATURES + ["words"])
    df.insert(0, "text", texts.values)
    df.to_parquet(cache)
    return df.set_index("text")


def spearman(a, b):
    if len(a) < 3 or np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return float("nan")
    return float(spearmanr(a, b).statistic)


HANNA_CRITERIA = ["Relevance", "Coherence", "Empathy", "Surprise", "Engagement", "Complexity"]


def load_hanna():
    """One row per HANNA story: mean ratings, split, source and text features."""
    raw = pd.read_csv("data/hanna/annotations.csv")
    d = raw.groupby(["Story ID", "Prompt", "Model", "Story"], sort=False)[HANNA_CRITERIA].mean().reset_index()
    d = d.merge(pd.read_csv("splits/hanna_stories.csv")[["Story ID", "split"]], on="Story ID")
    f = text_features(d.Story, "data/hanna/features.parquet")
    for k in FEATURES + ["words"]:
        d[k] = d.Story.map(f[k]).astype(float)
    d["is_human"] = d.Model == "Human"
    return d


def within_prompt(frame, pred, y):
    vals = [spearman(pred[g.index_pos], g[y].to_numpy()) for _, g in frame.groupby("Prompt")]
    return float(np.nanmean(vals))


def score_hanna(frame, pred, y):
    """Spearman with intervals for all stories, system stories and human stories."""
    frame = frame.reset_index(drop=True).assign(index_pos=lambda x: np.arange(len(x)))
    out = {}
    views = {"all": frame.index_pos.to_numpy(), "system": frame[~frame.is_human].index_pos.to_numpy(), "human": frame[frame.is_human].index_pos.to_numpy()}
    for name, idx in views.items():
        sub = frame.iloc[idx]
        yy, pp, gg = sub[y].to_numpy(), pred[idx], sub.Prompt.to_numpy()
        out[name] = {"n": int(len(sub)), "spearman": spearman(pp, yy), "ci95": cluster_ci(gg, lambda i: spearman(pp[i], yy[i]))}
    sysf = frame[~frame.is_human]
    out["system_within_prompt"] = within_prompt(sysf, pred, y)
    return out


def cluster_ci(groups, stat, n_boot=2000, seed=SEED):
    """95% percentile interval, resampling whole groups (prompts) with replacement.

    `stat(idx)` receives row positions and returns a number.
    """
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        v = stat(np.concatenate([members[i] for i in pick]))
        if not np.isnan(v):
            vals.append(v)
    if not vals:  # e.g. a constant prediction, where a correlation is undefined
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def ridge_all(K, y, tr, te, alphas=None):
    """Ridge with an intercept, for every strength in `alphas`, from a kernel matrix K over all rows.

    With K = X X^T this is ordinary (linear) ridge on X, but costs one n x n eigendecomposition
    instead of an SVD of the wide feature matrix. Any other positive semidefinite kernel, such as
    an RBF kernel, gives kernel ridge regression, a nonlinear probe. Centring K on the rows in `tr`
    gives the intercept.
    """
    Ktt, Kxt = K[np.ix_(tr, tr)], K[np.ix_(te, tr)]
    rm, tm = Ktt.mean(0), Ktt.mean()
    Kc = Ktt - rm[:, None] - rm[None, :] + tm
    Kxc = Kxt - Kxt.mean(1, keepdims=True) - rm[None, :] + tm
    lam, U = np.linalg.eigh(Kc)
    lam = np.clip(lam, 0, None)
    if alphas is None:   # spans from almost no shrinkage to shrinking everything
        pos_ = lam[lam > 1e-8 * lam.max()]
        alphas = np.logspace(np.log10(pos_.min() / 10), np.log10(pos_.max() * 10), 30)
    ym = y[tr].mean()
    uy = U.T @ (y[tr] - ym)
    dual = U @ (uy[:, None] / (lam[:, None] + alphas[None, :]))     # [train, alphas]
    return Kxc @ dual + ym, alphas
