"""Which words go with each of the probe's strongest features, across LitBench training stories.

    PYTHONPATH=src .venv/bin/python src/litbench_feature_words.py

For every training story it counts words, word pairs and punctuation marks per 1,000 tokens of text. For each of
the probe's 100 strongest features it then lists the tokens whose rate rises most with the feature's activation
(rank correlation across stories, after removing what story length predicts from both). This is a story-level
link: it says which words are common in stories where the feature is strong, not where in the story it fires
(litbench_feature_spots.py shows that).

Writes results/litbench_features/words.csv and words.txt.
"""
import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.feature_extraction.text import CountVectorizer

from probe_litbench import CACHE, RES, SRC, load_pairs

OUT = f"{RES}/litbench_features"
N_SHOW = 14


def main():
    os.makedirs(OUT, exist_ok=True)
    P, S, _ = load_pairs()
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    mem = pd.read_csv(f"{RES}/litbench_families/probe_group_members.csv")
    raw = pd.read_parquet("data/litbench/train.parquet", columns=["chosen_story", "rejected_story"])
    pk = pd.read_csv(f"{SRC}/pairs_keys.csv")
    d = raw.iloc[pk.row.to_numpy()]
    texts = pd.concat([d.chosen_story.set_axis(pk.chosen_key), d.rejected_story.set_axis(pk.rejected_key)])
    texts = texts[~texts.index.duplicated()].reindex(S.key.iloc[tr_rows])
    # words keep their apostrophes; every punctuation mark is its own token; a line break is written as ⏎
    vec = CountVectorizer(token_pattern=r"[A-Za-z]+(?:['’][A-Za-z]+)?|⏎|[^\sA-Za-z0-9]", lowercase=True, ngram_range=(1, 2), min_df=300, dtype=np.float32)
    T = vec.fit_transform(texts.str.replace("\n", " ⏎ ")).tocsc()
    vocab = np.array(vec.get_feature_names_out())
    length = np.maximum(np.asarray(T[:, [i for i, v in enumerate(vocab) if " " not in v]].sum(1)).ravel(), 20.0)   # a few stories are all digits or symbols
    print(f"{T.shape[0]} stories, {T.shape[1]} tokens and token pairs", flush=True)
    wm = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r")
    A = np.asarray(wm[np.sort(tr_rows)][:, mem.feature.to_numpy()], np.float64)          # tr_rows is sorted already
    n = len(tr_rows)
    L = np.column_stack([np.ones(n), np.log(length), np.log(length) ** 2])
    resid = lambda Y: Y - L @ np.linalg.lstsq(L, Y, rcond=None)[0]
    z = lambda Y: (Y - Y.mean(0)) / Y.std(0)
    Ar = z(resid(np.apply_along_axis(rankdata, 0, A)))                                    # features: ranks, length removed
    rho = np.empty((T.shape[1], A.shape[1]), np.float32)
    for a in range(0, T.shape[1], 2000):                                                  # tokens: rate per token of text, ranks, length removed
        R = T[:, a:a + 2000].toarray() / length[:, None]
        R = z(resid(np.apply_along_axis(rankdata, 0, R)))
        rho[a:a + 2000] = (R.T @ Ar) / n
    rows, lines = [], []
    for j, f in enumerate(mem.itertuples(index=False)):
        up, down = np.argsort(-rho[:, j])[:N_SHOW], np.argsort(rho[:, j])[:N_SHOW // 2]
        rows += [dict(feature=f.feature, rank=f.rank, group=f.group, token=vocab[i], rho=float(rho[i, j])) for i in list(up) + list(down)]
        lines.append(f"#{f.rank:3d} {f.feature:6d} w {f.weight:+.3f} set {f.group} | more: " + ", ".join(f"{vocab[i]} {rho[i, j]:+.2f}" for i in up)
                     + " | less: " + ", ".join(f"{vocab[i]} {rho[i, j]:+.2f}" for i in down))
    pd.DataFrame(rows).to_csv(f"{OUT}/words.csv", index=False)
    open(f"{OUT}/words.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
