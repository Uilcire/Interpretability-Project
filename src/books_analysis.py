"""Published books: does what the Reddit probe learned carry over to books that Goodreads readers liked?

    PYTHONPATH=src .venv/bin/python src/litbench_cache.py books      # once
    PYTHONPATH=src .venv/bin/python src/books_analysis.py

Data: 984 Project Gutenberg books from Maharjan et al. (EACL 2017), each labelled "liked" (Goodreads average rating of
3.5 or more) or "not liked", in eight genres, with the authors' train / validation / test split. The notebook
notebooks/litbench_tokens_novels_colab.ipynb read up to 40 passages of 1,024 tokens from each book, evenly spaced from
start to end, and saved each passage the way a LitBench story is saved.

Three things about this data shape every number below.
  * The first and the last passage of a book hold Project Gutenberg front and end matter (web addresses, copyright
    lines, "End of ..."); the passages next to them do not (results/books/edges.csv). So a book's value is the mean
    over its inner passages, and the 44 books with fewer than three passages are left out.
  * Liked books are far more common in some genres (poetry 88%) than in others (detective stories 43%).
  * Liked books are much longer: a liked "short stories" book is typically a collection of 40+ passages, a not-liked
    one a single magazine story of 6. Length alone separates liked from not-liked books better than anything else here.
So books are compared within a genre, and also within a genre and at a similar length (token counts within a factor
of two).

1. Transfer. The probe trained on Reddit story pairs scores every passage, with no retraining. Of all pairs of one
   liked and one not-liked book, in what share does the liked book score higher? 50% is chance.
2. Themes. The same question for each of the ten themes of litbench_themes.py.
3. Features. For every SAE feature: its link with "liked" in books (genre and length removed), next to its link with
   winning on Reddit. Do the same features go with success in both places?
4. Probes trained on the books, on the authors' split, next to simple baselines.

Writes results/books/ : transfer.json, themes.csv, genre_levels.csv, features.csv, probe.json, probe_test_predictions.csv,
edges.csv. The shape of a book from start to end is in books_shape.py.
"""
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score

from common import SEED, cluster_ci
from litbench_themes import THEMES

DATA = os.environ.get("CS230_DATA", "data")
RES = os.environ.get("CS230_RESULTS", "results")
SRC, CACHE, OUT, PROBE = f"{DATA}/features/books_L12_16k_slices", f"{DATA}/cache/books", f"{RES}/books", f"{RES}/litbench_probe"
CS = np.logspace(-5, 0, 11)             # strengths tried for the probes trained on books (larger = weaker penalty)
BAND = np.log(2)                        # "similar length": token counts within a factor of two
PROSE = ["Detective_and_mystery_stories", "Fiction", "Historical_fiction", "Love_stories", "Science_fiction"]


def load():
    """Passages (rows of the cache) and books, with labels."""
    keys = open(f"{CACHE}/keys.txt").read().split("\n")[:-1]
    W = pd.read_csv(f"{SRC}/windows.csv").set_index("key").loc[keys].reset_index()
    B = pd.read_csv(f"{SRC}/books_meta_info.tsv", sep="\t").rename(columns=dict(Books="book", Genre="genre", Actual="liked", Split="split"))
    rating = {}
    for line in open(f"{SRC}/train_test_split_goodreads_avg_rating.yaml"):
        m = re.match(r"^- (.*): ([0-9.]+)\s*$", line)
        if m:
            rating[m.group(1).strip("'\"")] = float(m.group(2))
    B["rating"] = B.book.map(rating)
    assert set(B.book) == set(W.book) and B.rating.notna().all() and B.book.is_unique
    W["b"] = W.book.map({k: i for i, k in enumerate(B.book)})
    W["inner"] = (W.window > 0) & (W.window < W.n_windows - 1)            # not the first or the last passage of its book
    B["n_passages"] = np.bincount(W.b, minlength=len(B))
    B["tokens"] = W.groupby("b").book_tokens.first().to_numpy()
    B["log_tokens"] = np.log(B.tokens)
    return W, B


def load_passages(W):
    """Passages x features kept by the Reddit probe, standardised with the Reddit training stories' mean and SD;
    the same for the dense activations; and the Reddit probes' weights."""
    sae, dns = np.load(f"{PROBE}/weights_sae_mean.npz"), np.load(f"{PROBE}/weights_dense.npz")
    keep = sae["keep"]
    X = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r")
    X = np.concatenate([np.asarray(X[i:i + 2048][:, keep], np.float32) for i in range(0, len(W), 2048)])
    X -= sae["mu"].astype(np.float32)
    X /= sae["sd"].astype(np.float32)
    D = (np.asarray(np.load(f"{CACHE}/dense.npy", mmap_mode="r"), np.float32) - dns["mu"].astype(np.float32)) / dns["sd"].astype(np.float32)
    return X, D, keep, sae["w"].astype(np.float32), dns["w"].astype(np.float32)


def theme_scores(X, keep):
    """Passages x ten themes: the mean of each theme's member features."""
    col = {f: i for i, f in enumerate(keep)}
    return np.stack([X[:, [col[f] for f in fs]].mean(1) for _, fs in THEMES.values()], 1)


def book_mean(W, n_books, rows):
    """Sparse matrix that turns passage rows into book means over the passages in `rows`."""
    b = W.b.to_numpy()[rows]
    return csr_matrix((1.0 / np.bincount(b, minlength=n_books)[b], (b, rows)), shape=(n_books, len(W)), dtype=np.float32)


def pair_share(score, y, genre, logtok=None):
    """Share of (liked, not liked) pairs of books of one genre in which the liked book has the higher score.
    With logtok, only pairs of similar length count."""
    wins = total = 0.0
    for g in np.unique(genre):
        i, j = np.flatnonzero((genre == g) & (y == 1)), np.flatnonzero((genre == g) & (y == 0))
        d = score[i][:, None] - score[j][None, :]
        ok = np.ones(d.shape, bool) if logtok is None else np.abs(logtok[i][:, None] - logtok[j][None, :]) < BAND
        wins, total = wins + ((d > 0) & ok).sum() + 0.5 * ((d == 0) & ok).sum(), total + ok.sum()
    return wins / total if total else np.nan


def resid(v, Z):
    """v minus its least-squares fit on the columns of Z (v: books, or books x columns)."""
    v = np.asarray(v, np.float64)
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def controls(B, length=True):
    Z = pd.get_dummies(B.genre).to_numpy(np.float64)
    return np.column_stack([Z, B.log_tokens.to_numpy()]) if length else Z


def link(F, y, Z):
    """Correlation of each column of F with y across books, after removing the controls Z from both."""
    F, y = resid(F, Z), resid(y, Z)
    return (F / np.maximum(F.std(0), 1e-9) * (y / y.std())[:, None]).mean(0)


def summary(score, B):
    """One book score against liked / not liked and against the rating, with 95% intervals (books resampled)."""
    s, y, g, r, lt = score, B.liked.to_numpy(), B.genre.to_numpy(), B.rating.to_numpy(), B.log_tokens.to_numpy()
    ids, Zg, Zl = np.arange(len(B)), controls(B, False), controls(B, True)
    corr = lambda i, Z: spearmanr(resid(rankdata(s[i]), Z[i]), resid(rankdata(r[i]), Z[i]))[0]
    return dict(n_books=int(len(B)),
                same_genre=float(pair_share(s, y, g)), same_genre_ci=cluster_ci(ids, lambda i: pair_share(s[i], y[i], g[i])),
                same_genre_similar_length=float(pair_share(s, y, g, lt)), same_genre_similar_length_ci=cluster_ci(ids, lambda i: pair_share(s[i], y[i], g[i], lt[i])),
                all_pairs=float(roc_auc_score(y, s)), all_pairs_ci=cluster_ci(ids, lambda i: roc_auc_score(y[i], s[i])),
                rating_corr_genre_removed=float(corr(ids, Zg)), rating_corr_genre_removed_ci=cluster_ci(ids, lambda i: corr(i, Zg), n_boot=1000),
                rating_corr_genre_and_length_removed=float(corr(ids, Zl)), rating_corr_genre_and_length_removed_ci=cluster_ci(ids, lambda i: corr(i, Zl), n_boot=1000))


def show(name, v):
    f = lambda k: f"{100 * v[k]:.1f} [{100 * v[k + '_ci'][0]:.1f}, {100 * v[k + '_ci'][1]:.1f}]"
    c = lambda k: f"{v[k]:+.3f} [{v[k + '_ci'][0]:+.3f}, {v[k + '_ci'][1]:+.3f}]"
    print(f"{name:34s} n={v['n_books']:3d}  same genre {f('same_genre')}  + similar length {f('same_genre_similar_length')}"
          f"  rating corr {c('rating_corr_genre_removed')}  + length removed {c('rating_corr_genre_and_length_removed')}")


def fit(Xtr, ytr, Xva, yva, Xfit, yfit):
    """Ridge logistic regression: strength chosen on the validation books, then refit on train + validation."""
    best = None
    for C in CS:
        m = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
        loss = log_loss(yva, m.predict_proba(Xva)[:, 1], labels=[0, 1])
        if best is None or loss < best[0]:
            best = (loss, C)
    return LogisticRegression(C=best[1], max_iter=5000).fit(Xfit, yfit), float(best[1])


def main():
    os.makedirs(OUT, exist_ok=True)
    W, B0 = load()
    X, D, keep, w_sae, w_dense = load_passages(W)
    T = theme_scores(X, keep)
    win_s, win_d = X @ w_sae, D @ w_dense
    nB0 = len(B0)
    everything, inner = np.arange(len(W)), np.flatnonzero(W.inner)
    use = np.flatnonzero(B0.n_passages >= 3)                  # books that have inner passages
    B = B0.iloc[use].reset_index(drop=True)
    A = book_mean(W, nB0, inner)[use]                         # books x passages
    y, genre, nB = B.liked.to_numpy(), B.genre.to_numpy(), len(B)
    print(f"{nB0} books, {len(W)} passages; {nB} books with inner passages ({len(inner)} passages), {X.shape[1]} features")
    print("liked books by genre, and their length:")
    print(B.groupby("genre").agg(books=("liked", "size"), liked=("liked", "mean"), median_tokens_liked=("tokens", lambda t: t[B.liked[t.index] == 1].median()),
                                 median_tokens_not=("tokens", lambda t: t[B.liked[t.index] == 0].median())).round(2).to_string())

    # ---- 1. transfer of the Reddit probe
    s_book, d_book = A @ win_s, A @ win_d
    res = {"books": dict(all=int(nB0), with_inner_passages=int(nB), inner_passages=int(len(inner))),
           "reddit_sae_probe": summary(s_book, B), "reddit_dense_probe": summary(d_book, B),
           "length_log_tokens": summary(B.log_tokens.to_numpy(), B),
           "reddit_sae_probe_all_passages_all_books": summary(book_mean(W, nB0, everything) @ win_s, B0), "by_genre": {}}
    for sub, rows in [("prose_genres", np.flatnonzero(B.genre.isin(PROSE))), ("long_books_40_passages", np.flatnonzero(B.n_passages == 40)),
                      ("test_books", np.flatnonzero(B.split == "Test"))]:
        res[f"reddit_sae_probe_{sub}"] = summary(s_book[rows], B.iloc[rows].reset_index(drop=True))
    for k in [k for k in res if k.startswith(("reddit", "length"))]:
        show(k, res[k])
    lt = B.log_tokens.to_numpy()
    for g in np.unique(genre):
        r = np.flatnonzero(genre == g)
        ids = np.arange(len(r))
        res["by_genre"][g] = dict(n_liked=int(y[r].sum()), n_not=int((1 - y[r]).sum()), same_genre=float(pair_share(s_book[r], y[r], genre[r])),
                                  same_genre_ci=cluster_ci(ids, lambda i: pair_share(s_book[r][i], y[r][i], genre[r][i])),
                                  similar_length=float(pair_share(s_book[r], y[r], genre[r], lt[r])),
                                  similar_length_ci=cluster_ci(ids, lambda i: pair_share(s_book[r][i], y[r][i], genre[r][i], lt[r][i])))
        v = res["by_genre"][g]
        print(f"   {g:32s} {v['n_liked']:3d} liked {v['n_not']:3d} not   {100 * v['same_genre']:.1f} [{100 * v['same_genre_ci'][0]:.1f}, {100 * v['same_genre_ci'][1]:.1f}]"
              f"   similar length {100 * v['similar_length']:.1f} [{100 * v['similar_length_ci'][0]:.1f}, {100 * v['similar_length_ci'][1]:.1f}]")

    # ---- 2. themes
    Tb, rows, ids = A @ T, [], np.arange(nB)
    Zl = controls(B)
    for k, name in enumerate(THEMES):
        ci = cluster_ci(ids, lambda i: pair_share(Tb[i, k], y[i], genre[i]))
        cl = cluster_ci(ids, lambda i: pair_share(Tb[i, k], y[i], genre[i], lt[i]))
        rows.append(dict(theme=name, same_genre=pair_share(Tb[:, k], y, genre), lo=ci[0], hi=ci[1],
                         similar_length=pair_share(Tb[:, k], y, genre, lt), lo_len=cl[0], hi_len=cl[1],
                         rating_corr_genre_and_length_removed=spearmanr(resid(rankdata(Tb[:, k]), Zl), resid(rankdata(B.rating), Zl))[0]))
    Th = pd.DataFrame(rows)
    reddit = f"{RES}/litbench_features/themes.csv"
    if os.path.exists(reddit):                                # the same themes on Reddit: share of test pairs where the winner has more
        Th["reddit_share"] = Th.theme.map(pd.read_csv(reddit).set_index("theme").winner_has_more)
    Th.to_csv(f"{OUT}/themes.csv", index=False)
    print(Th.round(3).to_string(index=False))
    lv = pd.DataFrame((Tb - Tb.mean(0)) / Tb.std(0), columns=list(THEMES)).assign(genre=genre).groupby("genre").mean()
    lv["reddit_score"] = pd.Series((s_book - s_book.mean()) / s_book.std()).groupby(genre).mean()
    lv["share_liked"], lv["books"] = pd.Series(y).groupby(genre).mean(), pd.Series(y).groupby(genre).size()
    lv.to_csv(f"{OUT}/genre_levels.csv")
    print("mean level by genre, in SDs of a book:")
    print(lv.round(2).T.to_string())

    # ---- 3. features: link with "liked" in books, next to Reddit
    Xb = np.asarray(A @ X, np.float32)
    Zg = controls(B, False)
    r_g, r_l = link(Xb, y, Zg), link(Xb, y, Zl)
    fit_rows, te_rows = np.flatnonzero(B.split != "Test"), np.flatnonzero(B.split == "Test")
    r_fit, r_te = link(Xb[fit_rows], y[fit_rows], Zl[fit_rows]), link(Xb[te_rows], y[te_rows], Zl[te_rows])
    fa = pd.read_csv(f"{PROBE}/features_all.csv").set_index("feature").loc[keep]
    F = pd.DataFrame(dict(feature=keep, books_link=r_l, books_link_genre_only=r_g, books_link_train=r_fit, books_link_test=r_te,
                          length_link=link(Xb, lt, Zg), reddit_weight=fa.weight.to_numpy(), reddit_winner_has_more=fa.winner_has_more_train.to_numpy()))
    F.sort_values("books_link", ascending=False).to_csv(f"{OUT}/features.csv", index=False)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(300):
        i = rng.integers(0, nB, nB)
        rb = link(Xb[i], y[i], Zl[i])
        boots.append((spearmanr(rb, F.reddit_weight)[0], spearmanr(rb, F.reddit_winner_has_more)[0]))
    boots = np.array(boots)
    top, rw = np.argsort(-np.abs(r_fit))[:100], F.reddit_weight.to_numpy()
    rtop = np.argsort(-np.abs(rw))[:100]
    res["features"] = dict(
        corr_books_link_with_reddit_weight=float(spearmanr(r_l, rw)[0]), corr_books_link_with_reddit_weight_ci=np.percentile(boots[:, 0], [2.5, 97.5]).tolist(),
        corr_books_link_with_reddit_winner_share=float(spearmanr(r_l, F.reddit_winner_has_more)[0]),
        corr_books_link_with_reddit_winner_share_ci=np.percentile(boots[:, 1], [2.5, 97.5]).tolist(),
        corr_books_link_genre_only_with_reddit_weight=float(spearmanr(r_g, rw)[0]),
        corr_train_books_with_test_books=float(spearmanr(r_fit, r_te)[0]),
        top100_train_features_same_sign_in_test=float((np.sign(r_fit[top]) == np.sign(r_te[top])).mean()),
        top100_reddit_features_same_sign_in_books=float((np.sign(rw[rtop]) == np.sign(r_l[rtop])).mean()),
        corr_books_link_genre_only_with_length_link=float(spearmanr(r_g, F.length_link)[0]))
    print(json.dumps(res["features"], indent=1))

    # ---- 4. probes trained on the books (authors' split; books with inner passages)
    tr, va, te = [np.flatnonzero(B.split == s) for s in ["Train", "Val", "Test"]]
    z = lambda M: (M - M[fit_rows].mean(0)) / np.maximum(M[fit_rows].std(0), 1e-6)
    G = pd.get_dummies(B.genre).to_numpy(np.float32)
    GL = 30 * np.hstack([G, z(lt[:, None])]).astype(np.float32)             # x30: the penalty hardly touches the controls
    Xz, Dz = z(Xb), z(np.asarray(A @ D, np.float32))
    designs = {"genre": G, "length + genre": GL / 30, "Reddit score + length + genre": np.hstack([z(s_book[:, None]), GL / 30]),
               "ten themes + length + genre": np.hstack([z(Tb), GL / 30]),
               "SAE features": Xz, "SAE features + length + genre": np.hstack([Xz, GL]), "dense": Dz, "dense + length + genre": np.hstack([Dz, GL])}
    probe, preds, ids = {}, pd.DataFrame(dict(book=B.book[te], genre=genre[te], liked=y[te])), np.arange(len(te))

    def score_test(p, name, C=None):
        h = (p > 0.5).astype(int)
        probe[name] = dict(C=C, accuracy=float((h == y[te]).mean()), weighted_f1=float(f1_score(y[te], h, average="weighted")),
                           weighted_f1_ci=cluster_ci(ids, lambda i: f1_score(y[te][i], h[i], average="weighted")),
                           same_genre=float(pair_share(p, y[te], genre[te])), same_genre_ci=cluster_ci(ids, lambda i: pair_share(p[i], y[te][i], genre[te][i])),
                           similar_length=float(pair_share(p, y[te], genre[te], lt[te])),
                           similar_length_ci=cluster_ci(ids, lambda i: pair_share(p[i], y[te][i], genre[te][i], lt[te][i])))
        preds[name] = p
        v = probe[name]
        print(f"   {name:32s} weighted F1 {100 * v['weighted_f1']:.1f} [{100 * v['weighted_f1_ci'][0]:.1f}, {100 * v['weighted_f1_ci'][1]:.1f}]  accuracy {100 * v['accuracy']:.1f}"
              f"  same genre {100 * v['same_genre']:.1f} [{100 * v['same_genre_ci'][0]:.1f}, {100 * v['same_genre_ci'][1]:.1f}]"
              f"  + similar length {100 * v['similar_length']:.1f} [{100 * v['similar_length_ci'][0]:.1f}, {100 * v['similar_length_ci'][1]:.1f}]")

    print(f"probes trained on books: {len(tr)} train, {len(va)} validation, {len(te)} test books")
    score_test(np.ones(len(te)), "every book liked")
    for name, M in designs.items():
        m, C = fit(M[tr], y[tr], M[va], y[va], M[fit_rows], y[fit_rows])
        score_test(m.predict_proba(M[te])[:, 1], name, C)
    for a, b in [("SAE features + length + genre", "length + genre"), ("dense + length + genre", "length + genre")]:
        ha, hb = (preds[a].to_numpy() > 0.5) == y[te], (preds[b].to_numpy() > 0.5) == y[te]
        probe[f"accuracy: {a} minus {b}"] = dict(diff=float(ha.mean() - hb.mean()), ci=cluster_ci(ids, lambda i: ha[i].mean() - hb[i].mean()))
        print(f"   accuracy, {a} minus {b}: {100 * (ha.mean() - hb.mean()):+.1f} {np.round(100 * np.array(probe[f'accuracy: {a} minus {b}']['ci']), 1).tolist()}")
    # the length + genre baseline on all 290 of the authors' test books (it needs no passages), to set next to published numbers
    y0, l0 = B0.liked.to_numpy(), B0.log_tokens.to_numpy()
    tr0, va0, te0, f0 = [np.flatnonzero(B0.split == s) for s in ["Train", "Val", "Test"]] + [np.flatnonzero(B0.split != "Test")]
    Z0 = np.hstack([pd.get_dummies(B0.genre).to_numpy(np.float64), ((l0 - l0[f0].mean()) / l0[f0].std())[:, None]])
    m0, C0 = fit(Z0[tr0], y0[tr0], Z0[va0], y0[va0], Z0[f0], y0[f0])
    h0, i0 = m0.predict(Z0[te0]), np.arange(len(te0))
    probe["length + genre, all test books"] = dict(C=C0, test_books=int(len(te0)), accuracy=float((h0 == y0[te0]).mean()),
                                                   weighted_f1=float(f1_score(y0[te0], h0, average="weighted")),
                                                   weighted_f1_ci=cluster_ci(i0, lambda i: f1_score(y0[te0][i], h0[i], average="weighted")))
    v = probe["length + genre, all test books"]
    print(f"   length + genre on all {len(te0)} test books: weighted F1 {100 * v['weighted_f1']:.1f} [{100 * v['weighted_f1_ci'][0]:.1f}, {100 * v['weighted_f1_ci'][1]:.1f}]  accuracy {100 * v['accuracy']:.1f}")
    res["probe_split"] = dict(train=int(len(tr)), val=int(len(va)), test=int(len(te)))
    json.dump(probe, open(f"{OUT}/probe.json", "w"), indent=1)
    preds.to_csv(f"{OUT}/probe_test_predictions.csv", index=False)

    # ---- which features mark the first and the last passage (front and end matter)
    big = (W.n_windows >= 10).to_numpy()
    mid = big & (W.window >= 5).to_numpy() & (W.window < W.n_windows - 5).to_numpy()
    mu, sd, e = X[mid].mean(0), X[mid].std(0) + 1e-6, []
    for nm, k in [("first passage", 0), ("second passage", 1), ("second-to-last passage", -2), ("last passage", -1)]:
        mk = big & ((W.window == k) if k >= 0 else (W.window == W.n_windows + k)).to_numpy()
        dlt = (X[mk].mean(0) - mu) / sd
        e += [dict(where=nm, feature=int(keep[j]), sds_above_middle=float(dlt[j]), reddit_weight=float(w_sae[j])) for j in np.argsort(-dlt)[:15]]
        print(f"   {nm:24s} largest feature shift from the middle of the book: {dlt.max():.1f} SD; features more than 3 SD up: {(dlt > 3).sum()}")
    pd.DataFrame(e).to_csv(f"{OUT}/edges.csv", index=False)
    json.dump(res, open(f"{OUT}/transfer.json", "w"), indent=1)


if __name__ == "__main__":
    main()
