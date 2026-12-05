"""The shape of a book from start to end, and whether Reddit stories that share that shape win.

    PYTHONPATH=src .venv/bin/python src/books_shape.py

books_analysis.py compares one book with another, where genre and length get in the way. Here every comparison is
inside one book: each passage is measured against the mean of its own book, so genre, length, author and period drop
out. Only the 532 long books are used (40 passages, evenly spaced), without the first and the last passage, which hold
Project Gutenberg front and end matter. Every passage is 1,024 tokens read on its own, so a passage near the end has
seen no more text than one near the start.

1. Arcs. The Reddit probe's score and the ten themes of litbench_themes.py, by tenth of the book.
2. Position probes, trained on books only (no quality labels). "Ending": is this passage from the last tenth of its
   book (passages 36-39 of 40, counting from 1) or from the middle half? "Opening": the first tenth (passages 2-5)
   or the middle? Trained on the dataset's training books, strength chosen on its validation books, tested on its
   test books.
3. The same probes, unchanged, on Reddit stories cut into five equal parts, each part measured against the mean of
   its own story. Do they pick out the last and the first fifth?
4. Reader preference. In a LitBench test pair, does the winner's last fifth look more like a book ending than the
   loser's? Also with story length removed, and next to the full probe.
5. For every SAE feature: how much it rises or falls at the start and at the end, in books and in Reddit stories.

Writes results/books/ : shape.json, arc.csv, reddit_parts.csv, position_features.csv.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from books_analysis import OUT, PROBE, PROSE, RES, load, load_passages, theme_scores
from common import SEED, cluster_ci
from litbench_themes import THEMES
from probe_litbench import CACHE as RCACHE, load_pairs

OPEN, MID, END = np.arange(1, 5), np.arange(10, 30), np.arange(35, 39)     # passage numbers from 0; 0 and 39 are not used
TENTH = np.arange(40) // 4
CS = [1e-4, 1e-3, 1e-2]


def boot(c, rng, n=1000):
    """95% interval of the mean over books (first axis)."""
    bs = c[rng.integers(0, len(c), (n, len(c)))].mean(1)
    return np.percentile(bs, [2.5, 97.5], axis=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    W, B = load()
    X, _, keep, w_sae, _ = load_passages(W)
    long = np.flatnonzero(B.n_passages == 40)
    order = W.sort_values(["b", "window"]).index.to_numpy()
    first_row = pd.Series(np.arange(len(W)), index=W.b.to_numpy()[order]).groupby(level=0).first()
    rows = np.stack([order[first_row[b]:first_row[b] + 40] for b in long])            # long books x 40 passage rows
    assert (W.window.to_numpy()[rows] == np.arange(40)).all()
    inner = np.arange(1, 39)
    cube = np.empty((len(long), 40, X.shape[1]), np.float32)                           # centred on the book's inner passages
    for j in range(len(long)):
        x = X[rows[j]]
        cube[j] = x - x[inner].mean(0)
    del X
    genre, liked, split = B.genre.to_numpy()[long], B.liked.to_numpy()[long], B.split.to_numpy()[long]
    prose = np.isin(genre, PROSE)
    res = {"long_books": int(len(long)), "long_books_by_genre": pd.Series(genre).value_counts().to_dict(),
           "passages_used": dict(opening=(OPEN + 1).tolist(), middle=[int(MID[0] + 1), int(MID[-1] + 1)], ending=(END + 1).tolist())}
    print(f"{len(long)} long books ({prose.sum()} in the prose genres); split {pd.Series(split).value_counts().to_dict()}")

    # ---- 1. arcs of the Reddit score and the themes
    col = {f: i for i, f in enumerate(keep)}
    M = np.zeros((cube.shape[2], 1 + len(THEMES)), np.float32)
    M[:, 0] = w_sae
    for k, (_, fs) in enumerate(THEMES.values()):
        M[[col[f] for f in fs], k + 1] = 1 / len(fs)
    names = ["Reddit score"] + list(THEMES)
    V = cube @ M                                                                       # books x 40 x measures (centred)
    V /= V[:, inner].reshape(-1, V.shape[2]).std(0)                                    # in SDs of a passage within its book
    groups = {"all long books": np.ones(len(long), bool), "prose genres": prose, "Drama": genre == "Drama", "Poetry": genre == "Poetry",
              "liked (prose)": prose & (liked == 1), "not liked (prose)": prose & (liked == 0)}
    arc = []

    def add_arc(vals, name, gname, mask):                                              # vals: books x 40
        t = np.stack([vals[mask][:, inner[TENTH[inner] == k]].mean(1) for k in range(10)], 1)
        lo, hi = boot(t, rng)
        arc.extend(dict(measure=name, group=gname, books=int(mask.sum()), tenth=k + 1, mean=t[:, k].mean(), lo=lo[k], hi=hi[k]) for k in range(10))

    for gname, mask in groups.items():
        for k, name in enumerate(names):
            add_arc(V[:, :, k], name, gname, mask)
    a = pd.DataFrame(arc)
    print("by tenth of the book, in SDs of a passage (prose genres):")
    print(a[a.group == "prose genres"].pivot(index="measure", columns="tenth", values="mean").loc[names].round(2).to_string())
    slope = {}
    for k, name in enumerate(names):                                                   # last tenth minus first tenth, per book
        d = V[prose][:, END, k].mean(1) - V[prose][:, OPEN, k].mean(1)
        lo, hi = boot(d, rng)
        slope[name] = dict(end_minus_start=float(d.mean()), ci=[float(lo), float(hi)], share_of_books_rising=float((d > 0).mean()))
    res["end_minus_start_prose"] = slope
    print(pd.DataFrame(slope).T.round(3).to_string())

    # ---- 2. position probes, trained on books
    tr, va, te = [np.flatnonzero(split == s) for s in ["Train", "Val", "Test"]]

    def design(books, where):
        Xa = np.concatenate([cube[books][:, where].reshape(-1, cube.shape[2]), cube[books][:, MID].reshape(-1, cube.shape[2])])
        return Xa, np.r_[np.ones(len(books) * len(where)), np.zeros(len(books) * len(MID))], np.r_[np.repeat(books, len(where)), np.repeat(books, len(MID))]

    probes = {}
    for pname, where in [("ending", END), ("opening", OPEN)]:
        (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, gte) = design(tr, where), design(va, where), design(te, where)
        best = None
        for C in CS:
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
            loss = log_loss(yva, m.predict_proba(Xva)[:, 1])
            print(f"   {pname} probe  C={C:g}  validation loss {loss:.4f}  AUC {roc_auc_score(yva, m.decision_function(Xva)):.3f}", flush=True)
            if best is None or loss < best[0]:
                best = (loss, C, m)
        _, C, m = best
        s = m.decision_function(Xte)
        ids = np.arange(len(yte))
        w = m.coef_[0].astype(np.float32)
        probes[pname] = w
        logit = cube @ w                                                               # books x 40
        res[f"{pname}_probe"] = dict(C=C, train_books=int(len(tr)), val_books=int(len(va)), test_books=int(len(te)),
                                     test_auc=float(roc_auc_score(yte, s)), test_auc_ci=cluster_ci(gte, lambda i: roc_auc_score(yte[i], s[i]), n_boot=1000),
                                     test_auc_prose=float(roc_auc_score(yte[prose[gte]], s[prose[gte]])),
                                     test_books_where_the_marked_tenth_scores_highest=float(
                                         (np.stack([logit[te][:, inner[TENTH[inner] == k]].mean(1) for k in range(10)], 1).argmax(1) == (9 if pname == "ending" else 0)).mean()))
        print(f"{pname} probe on {len(te)} test books:", json.dumps(res[f"{pname}_probe"]))
        tmask = np.zeros(len(long), bool)
        tmask[te] = True
        add_arc(logit - logit[:, inner].mean(1, keepdims=True), f"{pname} probe (test books)", "test books", tmask)
        del Xtr, Xva, Xte
    a = pd.DataFrame(arc)
    a.to_csv(f"{OUT}/arc.csv", index=False)
    print(a[a.group == "test books"].pivot(index="measure", columns="tenth", values="mean").round(2).to_string())

    # per-feature shift at the start and at the end of a book (prose genres), as mean / SD over books
    def effect(where):
        d = cube[prose][:, where].mean(1) - cube[prose][:, MID].mean(1)             # books x features
        return d, d.mean(0), d.mean(0) / np.maximum(d.std(0), 1e-9)

    (d_open, b_open, b_open_d), (d_end, b_end, b_end_d) = effect(OPEN), effect(END)
    del cube

    # ---- 3. the same probes on Reddit stories, five parts each
    P, S, _ = load_pairs()
    sae = np.load(f"{PROBE}/weights_sae_mean.npz")
    mu, sd = sae["mu"].astype(np.float32), sae["sd"].astype(np.float32)
    sm = np.load(f"{RCACHE}/slice_mean.npy", mmap_mode="r")
    ntok = np.load(f"{RCACHE}/n_tokens.npy")
    n = len(S)
    Wp = np.stack([probes["ending"], probes["opening"]], 1)
    Tm = M[:, 1:]
    z, th, lvl = np.zeros((n, 5, 2), np.float32), np.zeros((n, 5, len(THEMES)), np.float32), np.zeros((n, 5, 2), np.float32)
    is_tr = (S.split == "train").to_numpy() & (ntok >= 250)
    acc = {k: np.zeros(len(keep)) for k in ["o", "oo", "e", "ee"]}
    for i in range(0, n, 1024):
        x = (np.asarray(sm[i:i + 1024][:, :, keep], np.float32) - mu) / sd             # stories x 5 x features
        lvl[i:i + 1024] = x @ Wp                                                       # not centred
        x -= x.mean(1, keepdims=True)                                                  # each part against its own story
        z[i:i + 1024], th[i:i + 1024] = x @ Wp, x @ Tm
        t = is_tr[i:i + 1024]
        if t.any():
            o, e = x[t, 0] - x[t, 1:4].mean(1), x[t, 4] - x[t, 1:4].mean(1)
            acc["o"] += o.sum(0); acc["oo"] += (o.astype(np.float64) ** 2).sum(0); acc["e"] += e.sum(0); acc["ee"] += (e.astype(np.float64) ** 2).sum(0)
        if (i // 1024) % 10 == 0:
            print(f"   Reddit stories {i} of {n}", flush=True)
    nt = is_tr.sum()
    r_open, r_end = acc["o"] / nt, acc["e"] / nt
    r_open_d = r_open / np.sqrt(np.maximum(acc["oo"] / nt - r_open ** 2, 1e-12))
    r_end_d = r_end / np.sqrt(np.maximum(acc["ee"] / nt - r_end ** 2, 1e-12))
    okk = (ntok >= 250) & S.split.notna().to_numpy()
    parts = []
    for k in range(5):
        row = dict(part=k + 1, ending_probe=float(z[okk, k, 0].mean()), opening_probe=float(z[okk, k, 1].mean()))
        row.update({name: float(th[okk, k, j].mean() / th[okk].reshape(-1, len(THEMES))[:, j].std()) for j, name in enumerate(THEMES)})
        parts.append(row)
    pd.DataFrame(parts).to_csv(f"{OUT}/reddit_parts.csv", index=False)
    print(pd.DataFrame(parts).set_index("part").T.round(2).to_string())
    te_s = okk & (S.split == "test").to_numpy()
    grp = pd.Series(np.r_[P.group.to_numpy(), P.group.to_numpy()], index=np.r_[P.c.to_numpy(), P.r.to_numpy()])
    grp = grp[~grp.index.duplicated()].reindex(np.flatnonzero(te_s)).to_numpy()

    def part_auc(j, k):                                                                # part k against the three middle parts, test stories
        s = np.r_[z[te_s, k, j], z[te_s, 1:4, j].ravel()]
        lab = np.r_[np.ones(te_s.sum()), np.zeros(3 * te_s.sum())]
        g = np.r_[grp, np.repeat(grp, 3)]
        return dict(auc=float(roc_auc_score(lab, s)), ci=cluster_ci(g, lambda i: roc_auc_score(lab[i], s[i]), n_boot=500),
                    stories_where_this_part_scores_highest=float((z[te_s, :, j].argmax(1) == k).mean()))

    res["on_reddit_stories"] = dict(test_stories=int(te_s.sum()),
                                    ending_probe_last_fifth_vs_middle=part_auc(0, 4), ending_probe_first_fifth_vs_middle=part_auc(0, 0),
                                    opening_probe_first_fifth_vs_middle=part_auc(1, 0), opening_probe_last_fifth_vs_middle=part_auc(1, 4))
    print(json.dumps(res["on_reddit_stories"], indent=1))

    # ---- 4. reader preference
    t = P[P.split == "test"]
    c, r, g = t.c.to_numpy(), t.r.to_numpy(), t.group.to_numpy()
    ids = np.arange(len(t))
    lt = np.log(np.maximum(ntok, 20)).astype(np.float64)
    Z = np.column_stack([np.ones(n), lt, lt ** 2])
    trs = (S.split == "train").to_numpy()
    full = pd.read_csv(f"{PROBE}/scores.csv").set_index("key").sae_mean.reindex(S.key).to_numpy()
    pref = {}

    def test(name, e):
        e = np.asarray(e, np.float64)
        e_len = e - Z @ np.linalg.lstsq(Z[trs], e[trs], rcond=None)[0]                  # story length removed (fit on training stories)
        out = {}
        for tag, v in [("plain", e), ("length_removed", e_len)]:
            h = ((v[c] - v[r]) > 0) + 0.5 * ((v[c] - v[r]) == 0)
            out[tag] = dict(winner_has_more=float(h.mean()), ci=cluster_ci(g, lambda i: h[i].mean()))
        out["corr_with_full_probe_score"] = float(spearmanr(e[te_s], full[te_s])[0])
        out["corr_with_length"] = float(spearmanr(e[te_s], lt[te_s])[0])
        pref[name] = out
        print(f"   {name:58s} winner has more: {100 * out['plain']['winner_has_more']:.1f} [{100 * out['plain']['ci'][0]:.1f}, {100 * out['plain']['ci'][1]:.1f}]"
              f"   length removed: {100 * out['length_removed']['winner_has_more']:.1f} [{100 * out['length_removed']['ci'][0]:.1f}, {100 * out['length_removed']['ci'][1]:.1f}]"
              f"   corr with full probe {out['corr_with_full_probe_score']:+.2f}, with length {out['corr_with_length']:+.2f}")

    print(f"reader preference, {len(t)} test pairs:")
    test("ending probe on the last fifth (against own story)", z[:, 4, 0])
    test("ending probe on the first fifth (against own story)", z[:, 0, 0])
    test("ending probe on the middle fifths (against own story)", z[:, 1:4, 0].mean(1))
    test("opening probe on the first fifth (against own story)", z[:, 0, 1])
    test("opening probe on the last fifth (against own story)", z[:, 4, 1])
    test("ending probe on the last fifth (level, not centred)", lvl[:, 4, 0])
    test("ending probe, mean of all fifths (level)", lvl[:, :, 0].mean(1))
    test("opening probe, mean of all fifths (level)", lvl[:, :, 1].mean(1))
    test("book-like shape: opening first + ending last", z[:, 0, 1] / z[trs, 0, 1].std() + z[:, 4, 0] / z[trs, 4, 0].std())
    test("story length (log tokens)", lt)
    # does the ending score add to the full probe? two numbers per story, fit on validation pairs
    v = P[P.split == "val"]
    e = z[:, 4, 0].astype(np.float64)
    e = (e - e[trs].mean()) / e[trs].std()
    f = (full - np.nanmean(full[trs])) / np.nanstd(full[trs])
    Dv = np.column_stack([f[v.c.to_numpy()] - f[v.r.to_numpy()], e[v.c.to_numpy()] - e[v.r.to_numpy()]])
    sign = np.where(np.arange(len(Dv)) % 2 == 0, 1.0, -1.0)                             # flip half the pairs so both classes exist
    m2 = LogisticRegression(C=1e3, fit_intercept=False).fit(Dv * sign[:, None], (sign > 0).astype(int))
    Dt = np.column_stack([f[c] - f[r], e[c] - e[r]])
    h_full, h_both = (Dt[:, 0] > 0).astype(float), ((Dt @ m2.coef_[0]) > 0).astype(float)
    pref["full_probe_plus_ending_score"] = dict(full_probe=float(h_full.mean()), both=float(h_both.mean()), weights=m2.coef_[0].tolist(),
                                                diff=float((h_both - h_full).mean()), diff_ci=cluster_ci(g, lambda i: (h_both[i] - h_full[i]).mean()))
    print("   full probe", round(100 * h_full.mean(), 1), " full probe + ending score", round(100 * h_both.mean(), 1), " weights", np.round(m2.coef_[0], 3).tolist(),
          " diff", round(100 * (h_both - h_full).mean(), 2), np.round(100 * np.array(pref["full_probe_plus_ending_score"]["diff_ci"]), 2).tolist())
    res["reader_preference_reddit_test_pairs"] = pref

    # ---- 5. per-feature shifts, books next to Reddit
    Fp = pd.DataFrame(dict(feature=keep, book_opening=b_open, book_opening_d=b_open_d, book_ending=b_end, book_ending_d=b_end_d,
                           reddit_opening=r_open, reddit_opening_d=r_open_d, reddit_ending=r_end, reddit_ending_d=r_end_d,
                           ending_probe_weight=probes["ending"], opening_probe_weight=probes["opening"], reddit_probe_weight=w_sae))
    Fp.to_csv(f"{OUT}/position_features.csv", index=False)
    cc = lambda a, b: float(spearmanr(Fp[a], Fp[b])[0])
    res["features_books_vs_reddit"] = dict(ending_with_ending=cc("book_ending_d", "reddit_ending_d"), opening_with_opening=cc("book_opening_d", "reddit_opening_d"),
                                           book_ending_with_reddit_opening=cc("book_ending_d", "reddit_opening_d"), book_opening_with_reddit_ending=cc("book_opening_d", "reddit_ending_d"),
                                           book_ending_with_book_opening=cc("book_ending_d", "book_opening_d"), reddit_ending_with_reddit_opening=cc("reddit_ending_d", "reddit_opening_d"),
                                           book_ending_with_reddit_probe_weight=cc("book_ending_d", "reddit_probe_weight"),
                                           book_opening_with_reddit_probe_weight=cc("book_opening_d", "reddit_probe_weight"))
    bs = []
    for _ in range(300):                                                               # interval: books resampled (Reddit side: 39,000 stories, taken as fixed)
        i = rng.integers(0, len(d_end), len(d_end))
        e_, o_ = d_end[i], d_open[i]
        bs.append((spearmanr(e_.mean(0) / np.maximum(e_.std(0), 1e-9), r_end_d)[0], spearmanr(o_.mean(0) / np.maximum(o_.std(0), 1e-9), r_open_d)[0]))
    bs = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    res["features_books_vs_reddit"].update(ending_with_ending_ci=bs[:, 0].tolist(), opening_with_opening_ci=bs[:, 1].tolist(), books=int(len(d_end)), reddit_stories=int(nt))
    print(json.dumps(res["features_books_vs_reddit"], indent=1))
    json.dump(res, open(f"{OUT}/shape.json", "w"), indent=1)


if __name__ == "__main__":
    main()
