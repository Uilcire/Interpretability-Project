"""One vector for a whole book: does keeping the order of its passages help?

    PYTHONPATH=src .venv/bin/python src/books_whole.py

books_analysis.py describes a book by the plain average of its passages, which forgets where in the book each
passage stands. Here a book is described in ways that keep the order:

  mean      the plain average of the inner passages (as before)
  thirds    the average of the first, middle and last third of the book, side by side
  shape     the mean, the slope from start to end, and the spread between passages

for three kinds of passage numbers: the ten themes plus the Reddit score (11 numbers), the dense activations
(2,304) and the SAE features (13,152; no spread, to save memory). Each description, together with book length
and genre, is given to the same probe as before (ridge logistic regression, strength chosen on the validation
books, tested once on the test books). The question is whether any order-keeping description beats the mean.

Second, for each theme: does a liked book rise or fall more from start to end than a not-liked book of the same
genre and similar length?

Every passage is still read alone (1,024 tokens), so nothing here can use links between far-apart passages
that the model would only see by reading them together.

Writes results/books/whole.json and whole_slopes.csv.
"""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score

from books_analysis import OUT, book_mean, fit, load, load_passages, pair_share, theme_scores
from common import cluster_ci
from litbench_themes import THEMES


def main():
    W, B0 = load()
    X, D, keep, w_sae, _ = load_passages(W)
    T = np.column_stack([theme_scores(X, keep), X @ w_sae])            # ten themes and the Reddit score, per passage
    names = list(THEMES) + ["Reddit score"]
    nB0 = len(B0)
    inner = np.flatnonzero(W.inner)
    use = np.flatnonzero(B0.n_passages >= 3)
    B = B0.iloc[use].reset_index(drop=True)
    y, genre, lt = B.liked.to_numpy(), B.genre.to_numpy(), B.log_tokens.to_numpy()
    b = W.b.to_numpy()
    place = (W.window / np.maximum(W.n_windows - 1, 1)).to_numpy()        # 0 = first passage of the book, 1 = last

    A = book_mean(W, nB0, inner)[use]
    third = np.minimum((place * 3).astype(int), 2)
    A3 = []
    for k in range(3):
        rows = inner[third[inner] == k]
        has = np.bincount(b[rows], minlength=nB0)[use] > 0
        A3.append((book_mean(W, nB0, rows)[use], has))
    # slope of a column over the book: least-squares slope against the passage's place
    cnt = np.bincount(b[inner], minlength=nB0)
    mean_place = np.bincount(b[inner], place[inner], minlength=nB0) / np.maximum(cnt, 1)
    dev = place[inner] - mean_place[b[inner]]
    ss = np.bincount(b[inner], dev ** 2, minlength=nB0)
    S = csr_matrix((dev / np.maximum(ss[b[inner]], 1e-9), (b[inner], inner)), shape=(nB0, len(W)), dtype=np.float32)[use]

    def describe(M, spread=True):
        mean = np.asarray(A @ M, np.float32)
        thirds = []
        for Ak, has in A3:
            part = np.asarray(Ak @ M, np.float32)
            part[~has] = mean[~has]                                    # a short book with no passage in this third
            thirds.append(part)
        out = {"mean": mean, "thirds": np.hstack(thirds)}
        shape = [mean, np.asarray(S @ M, np.float32)]
        if spread:
            shape.append(np.sqrt(np.maximum(np.asarray(A @ (M * M), np.float32) - mean ** 2, 0)))
        out["shape"] = np.hstack(shape)
        return out

    fit_rows = np.flatnonzero(B.split != "Test")
    tr, va, te = [np.flatnonzero(B.split == s) for s in ["Train", "Val", "Test"]]
    z = lambda M: (M - M[fit_rows].mean(0)) / np.maximum(M[fit_rows].std(0), 1e-6)
    GL = 30 * np.hstack([pd.get_dummies(B.genre).to_numpy(np.float32), z(lt[:, None])]).astype(np.float32)   # x30: hardly penalised
    long_te = B.n_passages.to_numpy()[te] == 40
    ids = np.arange(len(te))
    res, hits = {"books": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)), "test_with_40_passages": int(long_te.sum())}}, {}

    def run(name, M):
        Mz = np.hstack([z(M), GL]) if M is not None else GL / 30
        m, C = fit(Mz[tr], y[tr], Mz[va], y[va], Mz[fit_rows], y[fit_rows])
        h = m.predict(Mz[te])
        hits[name] = h == y[te]
        res[name] = {"numbers_per_book": int(0 if M is None else M.shape[1]), "C": C, "accuracy": float(hits[name].mean()),
                     "weighted_f1": float(f1_score(y[te], h, average="weighted")),
                     "weighted_f1_ci": cluster_ci(ids, lambda i: f1_score(y[te][i], h[i], average="weighted")),
                     "accuracy_long_books": float(hits[name][long_te].mean())}
        v = res[name]
        print(f"   {name:34s} {v['numbers_per_book']:6d} numbers  weighted F1 {100 * v['weighted_f1']:.1f} [{100 * v['weighted_f1_ci'][0]:.1f}, {100 * v['weighted_f1_ci'][1]:.1f}]"
              f"  accuracy {100 * v['accuracy']:.1f}  (books with 40 passages: {100 * v['accuracy_long_books']:.1f})", flush=True)

    print(f"{len(tr)} train, {len(va)} validation, {len(te)} test books ({long_te.sum()} of the test books have 40 passages). Every design also gets length and genre.")
    run("length + genre", None)
    for fam, M, spread in [("themes", T, True), ("dense", D, True), ("SAE", X, False)]:
        d = describe(M, spread)
        for kind in ["mean", "thirds", "shape"]:
            run(f"{fam}: {kind}", d[kind])
        for kind in ["thirds", "shape"]:
            a, c = hits[f"{fam}: {kind}"], hits[f"{fam}: mean"]
            diff, ci = float(a.mean() - c.mean()), cluster_ci(ids, lambda i: a[i].mean() - c[i].mean())
            res[f"accuracy, {fam}: {kind} minus mean"] = {"diff": diff, "ci": ci}
            print(f"   accuracy, {fam}: {kind} minus mean: {100 * diff:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]", flush=True)
        del d

    # ---- does the rise or fall of a theme differ between liked and not-liked books?
    print("\nRise from start to end (slope) of each theme: share of same-genre, similar-length pairs where the liked book rises more")
    slope, level = np.asarray(S @ T, np.float64), np.asarray(A @ T, np.float64)
    spread = np.sqrt(np.maximum(np.asarray(A @ (T * T), np.float64) - level ** 2, 0))
    longb = np.flatnonzero(B.n_passages == 40)
    Bl, rows = B.iloc[longb].reset_index(drop=True), []
    yl, gl, ll, il = Bl.liked.to_numpy(), Bl.genre.to_numpy(), Bl.log_tokens.to_numpy(), np.arange(len(longb))
    for j, name in enumerate(names):
        row = {"theme": name}
        for label, v in [("slope", slope[longb, j]), ("spread", spread[longb, j])]:
            row[f"{label}_liked_higher_pct"] = 100 * pair_share(v, yl, gl, ll)
            lo, hi = cluster_ci(il, lambda i: pair_share(v[i], yl[i], gl[i], ll[i]))
            row[f"{label}_lo"], row[f"{label}_hi"] = 100 * lo, 100 * hi
        row["mean_slope_liked"], row["mean_slope_not_liked"] = float(slope[longb, j][yl == 1].mean()), float(slope[longb, j][yl == 0].mean())
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/whole_slopes.csv", index=False)
    print(f"({len(longb)} books with 40 passages: {int(yl.sum())} liked, {int((1 - yl).sum())} not)")
    print(tab.round(2).to_string(index=False))
    json.dump(res, open(f"{OUT}/whole.json", "w"), indent=1)


if __name__ == "__main__":
    main()
