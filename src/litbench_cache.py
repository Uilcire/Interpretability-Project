"""Unpack the saved feature files into plain arrays on disk, so the probes can read them fast.

    PYTHONPATH=src .venv/bin/python src/litbench_cache.py            # LitBench and HANNA
    PYTHONPATH=src .venv/bin/python src/litbench_cache.py hanna      # only one of them
    PYTHONPATH=src .venv/bin/python src/litbench_cache.py litbench_flat    # the run without line breaks (litbench_flat_colab.ipynb)
    PYTHONPATH=src .venv/bin/python src/litbench_cache.py books            # passages from published books (litbench_tokens_novels_colab.ipynb)
    PYTHONPATH=src .venv/bin/python src/litbench_cache.py litbench_wordshuf litbench_parashuf litbench_allshuf   # litbench_levels_colab.ipynb
    PYTHONPATH=src .venv/bin/python src/litbench_cache.py plots plots_shuffled   # plot summaries of novels and films (plots_colab.ipynb)

Reads data/features/<name>_L12_16k_slices/chunk_*.npz once (written by the notebooks/litbench_*_colab.ipynb notebooks)
and writes to data/cache/<name>/ :

    keys.txt          one story key per line, in the order of the rows below
    n_tokens.npy      tokens per story
    slice_tokens.npy  stories x 5       tokens in each fifth of the story
    whole_mean.npy    stories x 16,384  log(1 + mean activation of each SAE feature over the story)
    whole_max.npy     stories x 16,384  log(1 + max activation)
    slice_mean.npy    stories x 5 x 16,384   log(1 + mean activation within each fifth)
    dense.npy         stories x 2,304   mean raw residual stream

Values are 16-bit floats, as in the saved files. LitBench takes about 12 GB of disk; open the arrays with
np.load(path, mmap_mode="r") so that only the rows in use are read into memory.

For "books" a row is one passage of 1,024 tokens, and only whole_mean.npy and dense.npy are written (1 GB, not 6 GB):
the passages all have the same length, and the place of a passage in its book is in windows.csv.
"""
import os
import sys
import time

import numpy as np

from litbench_features import N_FEATURES, _chunks, load_index

DATA = os.environ.get("CS230_DATA", "data")     # set CS230_DATA to read and write somewhere else, e.g. for a test
FOLDERS = {"litbench": f"{DATA}/features/litbench_L12_16k_slices", "hanna": f"{DATA}/features/hanna_L12_16k_slices",
           "litbench_flat": f"{DATA}/features/litbench_L12_16k_slices_flat",     # the run without line breaks
           "books": f"{DATA}/features/books_L12_16k_slices",                     # passages from published books
           "litbench_shuffled": f"{DATA}/features/litbench_L12_16k_slices_shuffled",   # sentences in random order
           "litbench_summary": f"{DATA}/features/litbench_L12_16k_slices_summary",     # plot summaries read alone
           "litbench_wordshuf": f"{DATA}/features/litbench_L12_16k_slices_wordshuf",   # words in random order inside each sentence
           "litbench_parashuf": f"{DATA}/features/litbench_L12_16k_slices_parashuf",   # paragraphs in random order
           "litbench_allshuf": f"{DATA}/features/litbench_L12_16k_slices_allshuf",     # all words in random order
           "plots": f"{DATA}/features/plots_L12_16k_slices",                           # plot summaries of novels and films, as written
           "plots_shuffled": f"{DATA}/features/plots_L12_16k_slices_shuffled"}         # the same, sentences in random order
# for these, skip whole_max.npy and slice_mean.npy
LIGHT = {"books", "litbench_shuffled", "litbench_summary", "litbench_wordshuf", "litbench_parashuf", "litbench_allshuf",
         "plots", "plots_shuffled"}


def build(name, src=None, out=None):
    src, out = src or FOLDERS[name], out or f"{DATA}/cache/{name}"
    os.makedirs(out, exist_ok=True)
    idx = load_index(src).drop_duplicates("key").sort_values(["chunk", "position"]).reset_index(drop=True)
    files, n = _chunks(src), len(idx)
    assert n, f"no saved stories in {src}"
    first = np.load(files[idx.chunk.iat[0]])
    S, H = first["slice_tokens"].shape[1], first["dense_mean"].shape[1]
    new = lambda fname, shape: np.lib.format.open_memmap(f"{out}/{fname}", mode="w+", dtype=np.float16, shape=shape)
    light = name in LIGHT
    wm, dn = new("whole_mean.npy", (n, N_FEATURES)), new("dense.npy", (n, H))
    wx, sm = (None, None) if light else (new("whole_max.npy", (n, N_FEATURES)), new("slice_mean.npy", (n, S, N_FEATURES)))
    n_tok, s_tok, t0 = np.zeros(n, np.int32), np.zeros((n, S), np.int32), time.time()
    for c, g in idx.groupby("chunk", sort=True):
        with np.load(files[c]) as f:
            z = {k: f[k] for k in f.files}
        k = len(z["keys"])
        assert z["keys"].tolist() == g.key.tolist(), f"chunk {c} does not match the index"
        rows, feat = np.repeat(np.arange(k * S), np.diff(z["indptr"])), z["feat"].astype(np.int64)
        mean, mx = np.zeros((k * S, N_FEATURES), np.float32), np.zeros((k * S, N_FEATURES), np.float32)
        mean[rows, feat], mx[rows, feat] = z["mean"], z["max"]
        mean, mx = mean.reshape(k, S, N_FEATURES), mx.reshape(k, S, N_FEATURES)
        w = (z["slice_tokens"] / z["n_tokens"][:, None]).astype(np.float32)
        a, b = g.index[0], g.index[-1] + 1
        wm[a:b] = np.log1p(np.einsum("ns,nsf->nf", w, mean))     # whole-story mean = token-weighted mean of the parts
        dn[a:b] = z["dense_mean"]
        if not light:
            wx[a:b] = np.log1p(mx.max(1))                        # whole-story max = max of the parts
            sm[a:b] = np.log1p(mean)
        n_tok[a:b], s_tok[a:b] = z["n_tokens"], z["slice_tokens"]
        if (c + 1) % 20 == 0:
            print(f"  {name}: {c + 1} of {len(files)} files, {time.time() - t0:.0f}s", flush=True)
    for m in (wm, wx, sm, dn):
        if m is not None:
            m.flush()
    np.save(f"{out}/n_tokens.npy", n_tok)
    np.save(f"{out}/slice_tokens.npy", s_tok)
    open(f"{out}/keys.txt", "w").write("\n".join(idx.key.tolist()) + "\n")
    print(f"{name}: {n} stories from {len(files)} files -> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["hanna", "litbench"]:
        build(name)
