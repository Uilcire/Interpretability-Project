"""Plot summaries of novels and films with reader ratings: one table for the Colab notebook, one with the labels.

    .venv/bin/python -I src/plots_build.py            # -I: the inputs are downloaded files, so no code is loaded from other folders

Inputs, each in its own folder under data/plots/raw/ (public files, downloaded on 2 December 2026):
  cmu_books/booksummaries.tar.gz            16,559 plot summaries of books from Wikipedia (Bamman and Smith 2013; CC BY-SA)
  cmu_movies/MovieSummaries.tar.gz          42,306 plot summaries of films from Wikipedia (Bamman, O'Connor and Smith 2013)
  imdb_basics/title.basics.tsv.gz           IMDb titles and years          } IMDb non-commercial datasets
  imdb_ratings/title.ratings.tsv.gz         IMDb mean rating and votes     }
  goodreads_works/goodreads_book_works.json.gz    ratings per work         } UCSD Book Graph (Wan and McAuley 2018)
  goodreads_books/goodreads_books.json.gz         titles and author ids    }
  goodreads_authors/goodreads_book_authors.json.gz  author names           }

A film is matched to IMDb by its title and release year; a book to Goodreads by its title and the author's last name.
A match is kept only when it is unambiguous (see `pick`). Writes data/plots/:
  plots.parquet     key, kind, split, text: what the notebook reads, in the order to process (test, validation, training)
  plots_meta.csv    key, kind, split, title, year, rating, votes, genres, words and ids: the labels, kept on the Mac
  build_log.json    counts at every step
"""
import gzip
import hashlib
import json
import os
import re
import sys
import tarfile
import unicodedata

import numpy as np
import pandas as pd

RAW, OUT = "data/plots/raw", "data/plots"
SEED = 230
MIN_WORDS, MAX_WORDS = 120, 1500          # summaries shorter than this say too little; longer ones are rare
MIN_VOTES = {"film": 1000, "novel": 500}  # enough raters for the mean to be stable
LOG = {}


def say(*a):
    print(*a, flush=True)


def norm(s):
    """A title or name reduced to lower-case letters and digits."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"&", " and ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def clean(text):
    """Wikipedia mark-up left in the summaries is removed; white space is collapsed."""
    t = re.sub(r"\{\{[^{}]*\}\}", " ", str(text))
    t = re.sub(r"<ref[^>]*>.*?</ref>|<[^>]+>", " ", t)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def member(tar_path, name):
    """One file from a tar archive, read in memory; nothing is unpacked to disk."""
    with tarfile.open(tar_path) as t:
        m = [x for x in t.getmembers() if x.isfile() and x.name.endswith(name)]
        assert len(m) == 1, f"{name} not found once in {tar_path}"
        return t.extractfile(m[0]).read().decode("utf-8")


def genres_of(s):
    try:
        return "|".join(sorted(json.loads(s).values()))
    except Exception:
        return ""


def pick(cands):
    """Of several candidates [(votes, id, ...)], the one to keep: the only one, or one with 5 times the votes of the next. Else None."""
    cands = sorted(cands, reverse=True)
    if len(cands) == 1 or (len(cands) > 1 and cands[0][0] >= 5 * max(cands[1][0], 1)):
        return cands[0]
    return None


def films():
    meta = pd.DataFrame([l.split("\t") for l in member(f"{RAW}/cmu_movies/MovieSummaries.tar.gz", "movie.metadata.tsv").splitlines()],
                        columns=["wiki_id", "freebase_id", "title", "date", "box_office", "runtime", "languages", "countries", "genres"])
    plots = pd.DataFrame([l.split("\t", 1) for l in member(f"{RAW}/cmu_movies/MovieSummaries.tar.gz", "plot_summaries.txt").splitlines() if "\t" in l],
                         columns=["wiki_id", "text"])
    F = plots.merge(meta, on="wiki_id", how="inner")
    F["year"] = pd.to_numeric(F.date.str.slice(0, 4), errors="coerce")
    LOG["film"] = {"summaries": len(plots), "with_metadata": len(F), "with_year": int(F.year.notna().sum())}
    F = F[F.year.notna()].copy()
    F["year"] = F.year.astype(int)

    R = pd.read_csv(f"{RAW}/imdb_ratings/title.ratings.tsv.gz", sep="\t")
    votes, rating = dict(zip(R.tconst, R.numVotes)), dict(zip(R.tconst, R.averageRating))
    by = {}                                                    # (normalised title, year) -> {tconst}
    with gzip.open(f"{RAW}/imdb_basics/title.basics.tsv.gz", "rt", encoding="utf-8") as h:
        head = next(h).rstrip("\n").split("\t")
        iT, iP, iO, iY = [head.index(c) for c in ["titleType", "primaryTitle", "originalTitle", "startYear"]]
        for line in h:
            p = line.rstrip("\n").split("\t")
            if p[iT] != "movie" or p[0] not in votes or not p[iY].isdigit():
                continue
            for t in {norm(p[iP]), norm(p[iO])}:
                if t:
                    by.setdefault((t, int(p[iY])), set()).add(p[0])
    rows, how = [], {"same_year": 0, "year_off_by_one": 0, "none": 0, "ambiguous": 0}
    for r in F.itertuples():
        t = norm(r.title)
        c = by.get((t, r.year))
        tag = "same_year"
        if not c:
            c, tag = (by.get((t, r.year - 1), set()) | by.get((t, r.year + 1), set())), "year_off_by_one"
        if not c:
            how["none"] += 1
            continue
        best = pick([(votes[x], x) for x in c])
        if best is None:
            how["ambiguous"] += 1
            continue
        how[tag] += 1
        rows.append({"kind": "film", "title": r.title, "year": r.year, "creator": "", "genres": genres_of(r.genres), "rating": rating[best[1]],
                     "votes": int(best[0]), "source_id": f"wiki:{r.wiki_id}", "rating_id": best[1], "text": clean(r.text),
                     "box_office": pd.to_numeric(r.box_office, errors="coerce")})
    LOG["film"]["match"] = how
    return pd.DataFrame(rows)


def novels():
    lines = [l.split("\t") for l in member(f"{RAW}/cmu_books/booksummaries.tar.gz", "booksummaries.txt").splitlines()]
    B = pd.DataFrame([l for l in lines if len(l) == 7], columns=["wiki_id", "freebase_id", "title", "author", "date", "genres", "text"])
    LOG["novel"] = {"summaries": len(lines), "well_formed": len(B), "with_author": int((B.author.str.strip() != "").sum())}
    B = B[B.author.str.strip() != ""].copy()
    last = lambda name: (norm(re.sub(r",.*$|\(.*?\)|\b(jr|sr|ii|iii)\b\.?", "", str(name), flags=re.I)).split() or [""])[-1]
    want = {}                                                  # (normalised title, author's last name) -> rows of B
    for i, r in enumerate(B.itertuples()):
        want.setdefault((norm(r.title), last(r.author)), []).append(i)
    titles = {k[0] for k in want}

    works = {}                                                 # best_book_id -> (ratings, mean rating, work id, year, original title)
    with gzip.open(f"{RAW}/goodreads_works/goodreads_book_works.json.gz", "rt", encoding="utf-8") as h:
        for line in h:
            d = json.loads(line)
            n = int(d.get("ratings_count") or 0)
            if n >= 50 and d.get("best_book_id"):
                works[d["best_book_id"]] = (n, int(d.get("ratings_sum") or 0) / n, d["work_id"], d.get("original_publication_year") or "", d.get("original_title") or "")
    authors = {}
    with gzip.open(f"{RAW}/goodreads_authors/goodreads_book_authors.json.gz", "rt", encoding="utf-8") as h:
        for line in h:
            d = json.loads(line)
            authors[d["author_id"]] = d["name"]
    cands, seen = {}, 0                                        # key of `want` -> [(ratings, work id, mean rating)]
    with gzip.open(f"{RAW}/goodreads_books/goodreads_books.json.gz", "rt", encoding="utf-8") as h:
        for line in h:
            seen += 1
            i = line.find('"book_id": "')
            if i < 0 or line[i + 12:line.find('"', i + 12)] not in works:      # a cheap test before the costly parse
                continue
            d = json.loads(line)
            w = works.get(d.get("book_id"))
            if w is None:
                continue
            ts = {norm(d.get("title_without_series") or ""), norm(d.get("title") or ""), norm(w[4])} & titles
            if not ts:
                continue
            for a in d.get("authors") or []:
                if a.get("role"):
                    continue                                   # translators, illustrators and so on
                ln = last(authors.get(a.get("author_id"), ""))
                for t in ts:
                    if (t, ln) in want:
                        cands.setdefault((t, ln), set()).add((w[0], w[2], w[1]))
    LOG["novel"].update(goodreads_books_read=seen, goodreads_works_with_50_ratings=len(works))
    rows, how = [], {"matched": 0, "none": 0, "ambiguous": 0}
    for k, idx in want.items():
        c = cands.get(k)
        if not c or len(idx) > 1:                              # two Wikipedia books with the same title and author name: skip
            how["none" if not c else "ambiguous"] += len(idx)
            continue
        best = pick(list(c))
        if best is None:
            how["ambiguous"] += 1
            continue
        how["matched"] += 1
        r = B.iloc[idx[0]]
        rows.append({"kind": "novel", "title": r.title, "year": pd.to_numeric(str(r.date)[:4], errors="coerce"), "creator": r.author, "genres": genres_of(r.genres),
                     "rating": round(best[2], 4), "votes": int(best[0]), "source_id": f"wiki:{r.wiki_id}", "rating_id": f"work:{best[1]}", "text": clean(r.text),
                     "box_office": np.nan})
    LOG["novel"]["match"] = how
    return pd.DataFrame(rows)


def main():
    which = [a for a in sys.argv[1:] if a in ("film", "novel")] or ["film", "novel"]
    parts = []
    for kind, fn in [("film", films), ("novel", novels)]:
        cache = f"{OUT}/matched_{kind}.parquet"
        if kind in which or not os.path.exists(cache):
            D = fn()
            D.to_parquet(cache, index=False)
            say(kind, json.dumps(LOG.get(kind)))
        parts.append(pd.read_parquet(cache))
    A = pd.concat(parts, ignore_index=True)
    A["words"] = A.text.str.split().str.len()
    A["key"] = [hashlib.md5(t.encode("utf-8")).hexdigest() for t in A.text]
    LOG["matched"] = A.kind.value_counts().to_dict()
    say("matched:", LOG["matched"])
    for kind in ["film", "novel"]:
        x = A[A.kind == kind]
        say(f"  {kind}: words median {x.words.median():.0f} (10th to 90th percentile {x.words.quantile(.1):.0f} to {x.words.quantile(.9):.0f}) | "
            f"votes median {x.votes.median():.0f} | rating mean {x.rating.mean():.2f}, SD {x.rating.std():.2f}")
    keep = A.words.between(MIN_WORDS, MAX_WORDS) & (A.votes >= A.kind.map(MIN_VOTES)) & ~A.key.duplicated(keep=False)
    LOG["dropped"] = {"too_short_or_long": int((~A.words.between(MIN_WORDS, MAX_WORDS)).sum()), "too_few_votes": int((A.votes < A.kind.map(MIN_VOTES)).sum()),
                      "same_text_twice": int(A.key.duplicated(keep=False).sum())}
    A = A[keep].copy()

    # ---- splits: a film by itself, a novel with every other novel of its author; 70% training, 15% validation, 15% test
    unit = np.where(A.kind == "novel", "author:" + A.creator.map(norm), "film:" + A.source_id)
    u = np.array([int(hashlib.md5(f"{SEED}:{x}".encode()).hexdigest()[:8], 16) / 16 ** 8 for x in unit])
    A["split"] = np.where(u < 0.15, "test", np.where(u < 0.30, "val", "train"))
    A["_o"] = [hashlib.md5(f"{SEED}:order:{k}".encode()).hexdigest() for k in A.key]
    A["_b"] = A.split.map({"test": 0, "val": 1, "train": 2})
    A = A.sort_values(["_b", "_o"]).drop(columns=["_o", "_b"]).reset_index(drop=True)
    LOG["kept"] = {k: {s: int(((A.kind == k) & (A.split == s)).sum()) for s in ["test", "val", "train"]} for k in ["film", "novel"]}
    LOG["kept_total"], LOG["words_total"] = len(A), int(A.words.sum())
    say("kept:", json.dumps(LOG["kept"]), "| total", len(A), "| words", int(A.words.sum()))
    A[["key", "kind", "split", "text"]].to_parquet(f"{OUT}/plots.parquet", index=False)
    A.drop(columns=["text"]).to_csv(f"{OUT}/plots_meta.csv", index=False)
    json.dump(LOG, open(f"{OUT}/build_log.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"wrote {OUT}/plots.parquet ({os.path.getsize(f'{OUT}/plots.parquet') / 1e6:.1f} MB), plots_meta.csv, build_log.json")


if __name__ == "__main__":
    main()
