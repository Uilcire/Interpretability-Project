"""Read the features-by-position files written by notebooks/litbench_features_colab.ipynb.

The notebook cuts each story's tokens into equal parts, in order (5 by default), and saves the mean
and max of every SAE feature in each part. A folder holds chunk_0000.npz, chunk_0001.npz, ... with up
to 256 stories each, stored sparsely: row (story * parts + part) owns the entries
indptr[row]:indptr[row + 1] of `feat` (feature number), `mean` and `max`.

A story's key is the MD5 of its exact text (story_key); in the HANNA folder it is the Story ID as text.
Needs numpy, pandas and scipy only. Example:

    from litbench_features import load_index, load_features
    folder = "data/features/litbench_L12_16k_slices"
    idx = load_index(folder)                         # one row per saved story
    X = load_features(folder, idx.key[:2000])        # whole-story features, in that order
    X["mean"], X["max"]                              # scipy CSR matrices, 2,000 x 16,384
    P = load_features(folder, idx.key[:2000], slices=True)
    P["slice_mean"][0]                               # the same for the first part of every story

All 50,310 stories at once take about 4 GB of memory for mean and max, so load only what a step needs.
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd
from scipy import sparse

N_FEATURES = 16384


def story_key(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _chunks(folder):
    return {int(os.path.basename(p)[len("chunk_"):-len(".npz")]): p for p in sorted(glob.glob(f"{folder}/chunk_*.npz"))}


def load_index(folder):
    """One row per saved story: key, chunk, position in the chunk, order, n_tokens, truncated.

    Uses index.csv when it lists exactly the chunk files present; otherwise rebuilds it from the files."""
    files, path = _chunks(folder), f"{folder}/index.csv"
    if os.path.exists(path):
        idx = pd.read_csv(path, dtype={"key": str})
        if set(idx.chunk) == set(files):
            return idx
    rows = []
    for c, p in files.items():
        with np.load(p) as z:
            rows += [dict(key=k, chunk=c, position=i, order=int(o), n_tokens=int(t), truncated=bool(tr))
                     for i, (k, o, t, tr) in enumerate(zip(z["keys"].tolist(), z["order"], z["n_tokens"], z["truncated"]))]
    return pd.DataFrame(rows, columns=["key", "chunk", "position", "order", "n_tokens", "truncated"])


def load_features(folder, keys=None, slices=False):
    """Features for the stories in `keys` (default: every saved story), in that order.

    Returns a dict with
      keys, n_tokens, slice_tokens   the stories, their token counts, and the tokens in each part
      mean, max                      whole-story SAE features, rebuilt from the parts (CSR, float32):
                                     mean = token-weighted mean of the parts' means, max = max of their maxes
      dense_mean                     mean raw residual stream of the whole story (stories x 2,304)
      slice_mean, slice_max          only with slices=True: one CSR matrix per part
    """
    idx = load_index(folder).drop_duplicates("key").set_index("key")
    keys = list(idx.index) if keys is None else [str(k) for k in keys]
    missing = [k for k in keys if k not in idx.index]
    if missing:
        raise KeyError(f"{len(missing)} of {len(keys)} stories are not in {folder}, e.g. {missing[0]}")
    want = idx.loc[keys].assign(out=np.arange(len(keys)))
    files, parts, out_rows = _chunks(folder), [], []
    for c, g in want.groupby("chunk", sort=True):
        with np.load(files[c]) as f:
            z = {k: f[k] for k in f.files}
        n, S = z["slice_tokens"].shape
        ind, ptr = z["feat"].astype(np.int32), z["indptr"]
        mean = sparse.csr_matrix((z["mean"].astype(np.float32), ind, ptr), shape=(n * S, N_FEATURES))
        mx = sparse.csr_matrix((z["max"].astype(np.float32), ind, ptr), shape=(n * S, N_FEATURES))
        sel = g.position.to_numpy()
        w = (z["slice_tokens"] / z["n_tokens"][:, None]).astype(np.float32).ravel()
        W = sparse.csr_matrix((w, (np.repeat(np.arange(n), S), np.arange(n * S))), shape=(n, n * S))
        whole_max = mx[0::S]
        for s in range(1, S):
            whole_max = whole_max.maximum(mx[s::S])
        part = dict(mean=(W @ mean).tocsr()[sel], max=whole_max.tocsr()[sel], dense_mean=z["dense_mean"][sel].astype(np.float32),
                    n_tokens=z["n_tokens"][sel], slice_tokens=z["slice_tokens"][sel])
        if slices:
            part["slice_mean"] = [mean[s::S][sel] for s in range(S)]
            part["slice_max"] = [mx[s::S][sel] for s in range(S)]
        parts.append(part)
        out_rows.append(g.out.to_numpy())
    back = np.argsort(np.concatenate(out_rows)) if parts else np.zeros(0, int)   # chunk order -> the order asked for
    stack = lambda ms: sparse.vstack(ms, format="csr")[back].astype(np.float32)
    res = dict(keys=keys, mean=stack([p["mean"] for p in parts]), max=stack([p["max"] for p in parts]))
    for k in ["dense_mean", "n_tokens", "slice_tokens"]:
        res[k] = np.concatenate([p[k] for p in parts])[back]
    if slices:
        S = len(parts[0]["slice_mean"])
        res["slice_mean"] = [stack([p["slice_mean"][s] for p in parts]) for s in range(S)]
        res["slice_max"] = [stack([p["slice_max"][s] for p in parts]) for s in range(S)]
    return res
