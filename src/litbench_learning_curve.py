"""How the LitBench probe's accuracy grows with the number of training prompts.

    PYTHONPATH=src .venv/bin/python src/litbench_learning_curve.py

Training prompts are put in a fixed shuffled order (the order notebooks/litbench_flat_colab.ipynb reads them in).
The SAE probe of probe_litbench.py is fitted on the pairs of the first prompts only, for several sizes, with the
penalty chosen on all validation pairs, and scored on all test pairs. The 5% firing filter uses all training
stories; inputs are standardised by the training stories in use.

Writes results/litbench_probe/learning_curve.json.
"""
import hashlib
import json
import time

import numpy as np

from probe_litbench import CACHE, LAMS, MIN_ACTIVE, OUT, acc, design, firing, fit_path, load_pairs, standardise
from common import cluster_ci

SEED = 230
SIZES = [5000, 10000, 20000, 30000, None]     # training stories read, in prompt order; None = all


def group_rank(groups):
    """Place of each prompt group in the fixed shuffled order."""
    h = {g: hashlib.md5(f"{SEED}:group:{g}".encode()).hexdigest() for g in set(groups)}
    order = {g: i for i, g in enumerate(sorted(h, key=h.get))}
    return np.array([order[g] for g in groups])


def main():
    P, S, info = load_pairs()
    tr, va, te = [P[P.split == sp] for sp in ["train", "val", "test"]]
    rank = group_rank(tr.group.to_numpy())
    all_rows = np.flatnonzero((S.split == "train").to_numpy())
    keep = np.flatnonzero(firing(CACHE, all_rows) >= MIN_ACTIVE)
    X = design("mean", CACHE, keep)
    # stories of the training prompts, in the order they would be read
    first = {}
    for rk, c, r in sorted(zip(rank, tr.c, tr.r)):
        first.setdefault(c, len(first)); first.setdefault(r, len(first))
    place = np.array([max(first[c], first[r]) for c, r in zip(tr.c, tr.r)])     # stories needed before the pair is complete
    out = []
    for n in SIZES:
        t0 = time.time()
        use = place < (n or len(first))
        sub = tr[use]
        rows = np.union1d(sub.c, sub.r)
        standardise(X, rows)
        w, lam, path = fit_path(X, (sub.c.to_numpy(), sub.r.to_numpy()), (va.c.to_numpy(), va.r.to_numpy()), LAMS)
        s = X @ w.astype(np.float32)
        m = s[te.c.to_numpy()] - s[te.r.to_numpy()]
        mv = s[va.c.to_numpy()] - s[va.r.to_numpy()]
        row = dict(train_stories=int(len(rows)), train_pairs=int(len(sub)), train_prompts=int(sub.group.nunique()), lam=lam,
                   val=acc(mv), test=acc(m), test_ci95=cluster_ci(te.group.to_numpy(), lambda i: acc(m[i])))
        out.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, f"{time.time() - t0:.0f}s", flush=True)
        json.dump({"pairs": info, "curve": out}, open(f"{OUT}/learning_curve.json", "w"), indent=1)


if __name__ == "__main__":
    main()
