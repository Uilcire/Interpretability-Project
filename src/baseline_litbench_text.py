"""Two stronger text baselines for LitBench pairs, to judge what the activation probes add.

    PYTHONPATH=src .venv/bin/python src/baseline_litbench_text.py

  layout      22 simple statistics of how the text is laid out and punctuated (paragraphs, sentence length,
              quotation marks, ...), with length, sentiment and readability
  words       counts of words and word pairs (TF-IDF), a linear model on about 100,000 inputs
Same pairs, splits and scoring as probe_litbench.py. Writes results/litbench_probe/text_baselines.json.
"""
import json
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import probe_litbench as pl
from common import FEATURES, SEED
from probe_litbench import OUT, acc, load_pairs, report, standardise, fit_path

paras = lambda t: [p for p in re.split(r"\n\s*\n", t) if p.strip()]
LAYOUT = {
    "newlines_per_1000_chars": lambda t: 1000 * t.count("\n") / len(t),
    "blank_lines_per_1000_chars": lambda t: 1000 * t.count("\n\n") / len(t),
    "log_paragraphs": lambda t: np.log1p(len(paras(t))),
    "log_mean_paragraph_words": lambda t: np.log1p(np.mean([len(p.split()) for p in paras(t)] or [0])),
    "log_mean_sentence_words": lambda t: np.log1p(len(t.split()) / max(len(re.findall(r"[.!?]+", t)), 1)),
    "quote_marks_per_1000_chars": lambda t: 1000 * (t.count('"') + t.count("“")) / len(t),
    "commas_per_100_words": lambda t: 100 * t.count(",") / max(len(t.split()), 1),
    "asterisks_per_1000_chars": lambda t: 1000 * t.count("*") / len(t),
    "double_spaces_per_1000_chars": lambda t: 1000 * t.count("  ") / len(t),
    "chars_per_word": lambda t: len(t) / max(len(t.split()), 1),
    "uppercase_share": lambda t: sum(c.isupper() for c in t) / len(t),
    "non_ascii_share": lambda t: sum(ord(c) > 127 for c in t) / len(t),
    "question_marks_per_100_words": lambda t: 100 * t.count("?") / max(len(t.split()), 1),
    "exclamations_per_100_words": lambda t: 100 * t.count("!") / max(len(t.split()), 1),
    "ellipses_per_100_words": lambda t: 100 * t.count("...") / max(len(t.split()), 1),
    "type_token_ratio_200": lambda t: len({w.lower() for w in t.split()[:200]}) / max(len(t.split()[:200]), 1),
    "starts_with_quote": lambda t: float(t.lstrip()[:1] in '"“'),
    "ends_with_quote": lambda t: float(t.rstrip()[-1:] in '"”'),
    "starts_with_space": lambda t: float(t[:1].isspace()),
    "ends_with_space": lambda t: float(t[-1:].isspace()),
    "curly_quotes": lambda t: float(any(c in t for c in "“”‘’")),
    "html_entity": lambda t: float(bool(re.search(r"&(?:amp|gt|lt|nbsp|#x200B);", t))),
}


def main():
    P, S, info = load_pairs()
    raw = pd.read_parquet("data/litbench/train.parquet")
    pk = pd.read_csv(f"{pl.SRC}/pairs_keys.csv")
    d = raw.iloc[pk.row.to_numpy()]
    texts = pd.concat([d.chosen_story.set_axis(pk.chosen_key), d.rejected_story.set_axis(pk.rejected_key)])
    texts = texts[~texts.index.duplicated()].reindex(S.key).fillna("x")
    tr, va = [(P[P.split == sp].c.to_numpy(), P[P.split == sp].r.to_numpy()) for sp in ["train", "val"]]
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    res = {}

    X = np.column_stack([texts.map(f).to_numpy(np.float32) for f in LAYOUT.values()] + [np.nan_to_num(S[FEATURES + list(pl.MARKERS)].to_numpy(np.float32))])
    standardise(X, tr_rows)
    w, lam, _ = fit_path(X, tr, va, [1e-6])
    s = X @ w.astype(np.float32)
    res["layout"] = report(P, s)
    res["layout"]["weights"] = dict(zip(list(LAYOUT) + FEATURES + list(pl.MARKERS), w.round(4).tolist()))
    print("layout statistics: test", round(res["layout"]["test"]["accuracy"], 3), res["layout"]["test"]["ci95"], "| clean pairs",
          round(res["layout"]["test_subsets"]["clean (no Reddit notes in either story)"]["accuracy"], 3))
    print("  largest weights:", sorted(res["layout"]["weights"].items(), key=lambda kv: -abs(kv[1]))[:8])
    pd.DataFrame({"key": S.key, "layout": s}).to_csv(f"{OUT}/scores_layout.csv", index=False)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=20, max_features=100_000, sublinear_tf=True, dtype=np.float32)
    vec.fit(texts.iloc[tr_rows])
    T = vec.transform(texts).tocsr()
    diff = lambda pr: T[pr[0]] - T[pr[1]]
    Dtr, flip = diff(tr), np.random.default_rng(SEED).random(len(tr[0])) < 0.5
    Dtr = sparse.diags(np.where(flip, -1.0, 1.0).astype(np.float32)) @ Dtr
    best = None
    for C in [0.03, 0.1, 0.3, 1, 3, 10]:
        m = LogisticRegression(fit_intercept=False, C=C, max_iter=2000).fit(Dtr, (~flip).astype(int))
        v = acc(np.asarray(diff(va) @ m.coef_[0]).ravel())
        print(f"  words C={C}: val {v:.3f}")
        if best is None or v > best[0]:
            best = (v, C, m.coef_[0].copy())
    s = np.asarray(T @ best[2]).ravel()
    res["words"] = report(P, s)
    res["words"].update(C=best[1], inputs=int(T.shape[1]))
    vocab = np.array(vec.get_feature_names_out())
    order = np.argsort(best[2])
    res["words"]["most_winning"], res["words"]["most_losing"] = vocab[order[-40:]][::-1].tolist(), vocab[order[:40]].tolist()
    print("words and word pairs: test", round(res["words"]["test"]["accuracy"], 3), res["words"]["test"]["ci95"], "| clean pairs",
          round(res["words"]["test_subsets"]["clean (no Reddit notes in either story)"]["accuracy"], 3))
    print("  most winning:", res["words"]["most_winning"])
    print("  most losing:", res["words"]["most_losing"])
    pd.DataFrame({"key": S.key, "words": s}).to_csv(f"{OUT}/scores_words.csv", index=False)
    json.dump(res, open(f"{OUT}/text_baselines.json", "w"), indent=1)


if __name__ == "__main__":
    main()
