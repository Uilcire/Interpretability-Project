"""Build the comparisons that an outside judge (a large hosted model) will read. Costs nothing: no model is called.

    .venv/bin/python -I src/litbench_judge_pairs.py

Three sets, all written to results/litbench_judge/comparisons.jsonl (one comparison per line):

  steer     For each of the 200 steering openings and each chosen push: the model's unsteered continuation against its
            steered continuation of the same opening. The judge sees the opening and the two continuations as A and B,
            in an order fixed by a hash, and is not told that anything was steered.
  human     The author's own continuation (the story's next 160 tokens) against the model's unsteered one.
  votes     Whole stories: the winner and the loser of test pairs (the 100 pairs of the steering openings first, then
            more test pairs). This measures how often the judge agrees with the readers' votes, which is what gives
            its preferences on the other two sets a meaning.

The exact opening is rebuilt from the token pieces saved by the word-by-word run (data/features/litbench_L12_tokens):
the steering notebook gave the model the first 128 tokens of the story. The rebuild is checked against the counts
(words, quotation marks, line breaks) that the notebook saved for the author's continuation of every opening.
"""
import csv
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

DATA, RES = os.environ.get("CS230_DATA", "data"), os.environ.get("CS230_RESULTS", "results")
STEER, TOKENS, OUT = f"{DATA}/steering/litbench_L12_steering", f"{DATA}/features/litbench_L12_tokens", f"{RES}/litbench_judge"
OPEN_TOKENS, NEW_TOKENS = 128, 160
N_VOTE_PAIRS = 500                       # whole-story pairs for the agreement with readers
CONDITIONS = [("mean_difference", -0.2), ("mean_difference", -0.1), ("mean_difference", 0.1), ("mean_difference", 0.2), ("mean_difference", 0.4),
              ("probe", -0.2), ("probe", 0.2), ("random 1", 0.2), ("theme: Language errors", 0.2), ("theme: Language errors", -0.1),
              ("theme: Dialogue scenes", 0.2), ("theme: Stakes and turns", 0.2), ("prompt_good", 0.0)]


def text_counts(s):                      # as in the steering notebook
    words = s.split()
    n = max(len(words), 1)
    return {"words": len(words), "quote_marks_per_100_words": 100 * sum(s.count(q) for q in '"“”') / n, "line_breaks_per_100_words": 100 * s.count("\n") / n}


def pieces_of(keys):
    """Token pieces (as text) of the given stories, from the word-by-word run."""
    want, out = set(keys), {}
    for f in sorted(glob.glob(f"{TOKENS}/chunk_*.npz")):
        z = np.load(f, allow_pickle=False)
        ks = z["keys"].tolist()
        if not want & set(ks):
            continue
        stories = bytes(z["tokens_utf8"]).decode("utf-8").split("\x1e")
        for k, s in zip(ks, stories):
            if k in want:
                out[k] = [p.replace("▁", " ") for p in s.split("\x1f")]
    return out


def first_is_a(*parts):
    return int(hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest(), 16) % 2 == 0


def main():
    os.makedirs(OUT, exist_ok=True)
    csv.field_size_limit(10 ** 9)
    A = pd.concat([pd.read_csv(p, keep_default_na=False, dtype={"key": str}) for p in sorted(glob.glob(f"{STEER}/texts_*.csv"))], ignore_index=True)
    base = A[A.direction == "none"].drop_duplicates("key").set_index("key")
    human = A[A.direction == "human"].drop_duplicates("key").set_index("key")
    keys = list(base.index)
    P = pieces_of(keys)
    assert len(P) == len(keys), f"token pieces found for {len(P)} of {len(keys)} openings"

    # ---- rebuild the openings and check them against what the notebook saved
    opening, author, bad = {}, {}, []
    for k in keys:
        p = P[k]
        opening[k], author[k] = "".join(p[:OPEN_TOKENS]), "".join(p[OPEN_TOKENS:OPEN_TOKENS + NEW_TOKENS])
        c = text_counts(author[k])
        if c["words"] != int(human.words[k]) or abs(c["quote_marks_per_100_words"] - float(human.quote_marks_per_100_words[k])) > 1e-6 \
                or abs(c["line_breaks_per_100_words"] - float(human.line_breaks_per_100_words[k])) > 1e-6:
            bad.append(k)
    print(f"openings rebuilt: {len(keys)} | author's continuation differs from the notebook's counts for {len(bad)} of them")
    assert len(bad) <= 0.02 * len(keys), "the rebuilt openings do not match the steering run"
    keys = [k for k in keys if k not in bad]
    lead = sum(1 for t in base.text if t[:1] in " \n")
    print(f"unsteered continuations that start with white space: {lead} of {len(base)} (the others continue a word or start with punctuation)")

    rows = []
    AX = A.set_index(["key", "direction", "scale"]).sort_index()
    for k in keys:
        for d, c in CONDITIONS:
            t = AX.loc[(k, d, c), "text"]
            t = t.iloc[0] if not isinstance(t, str) else t
            a_first = first_is_a("steer", k, d, c)
            x, y = (base.text[k], t) if a_first else (t, base.text[k])
            rows.append({"id": f"steer|{k}|{d}|{c:+g}", "set": "steer", "key": k, "group": int(base.group[k]), "role": base.role[k], "direction": d, "scale": c,
                         "a_is": "unsteered" if a_first else "steered", "opening": opening[k], "a": x, "b": y})
        a_first = first_is_a("human", k)
        x, y = (base.text[k], author[k]) if a_first else (author[k], base.text[k])
        rows.append({"id": f"human|{k}", "set": "human", "key": k, "group": int(base.group[k]), "role": base.role[k], "direction": "author", "scale": 0.0,
                     "a_is": "unsteered" if a_first else "author", "opening": opening[k], "a": x, "b": y})

    # ---- whole stories: winner against loser of test pairs
    pk = pd.read_csv(f"{DATA}/features/litbench_L12_16k_slices/pairs_keys.csv")
    raw = pd.read_parquet(f"{DATA}/litbench/train.parquet", columns=["prompt", "chosen_story", "rejected_story"])
    te = pk[pk.split == "test"].drop_duplicates("group")            # one pair per prompt
    mine = te[te.chosen_key.isin(keys) | te.rejected_key.isin(keys)]
    rest = te[~te.index.isin(mine.index)].sample(frac=1, random_state=230)
    votes = pd.concat([mine, rest]).head(N_VOTE_PAIRS)
    for r in votes.itertuples():
        w, l = raw.chosen_story.iloc[r.row], raw.rejected_story.iloc[r.row]
        a_first = first_is_a("votes", r.row)
        rows.append({"id": f"votes|{r.row}", "set": "votes", "key": str(r.row), "group": int(r.group), "role": "", "direction": "readers", "scale": 0.0,
                     "a_is": "winner" if a_first else "loser", "opening": "", "prompt": str(raw.prompt.iloc[r.row]), "a": w if a_first else l, "b": l if a_first else w})

    with open(f"{OUT}/comparisons.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    T = pd.DataFrame(rows)
    chars = T.opening.str.len() + T.a.str.len() + T.b.str.len()
    print(T.groupby("set").size().to_dict(), "| comparisons in all:", len(T))
    print("characters per comparison, by set:", (chars.groupby(T.set).mean().round(0)).to_dict(), "| total characters:", int(chars.sum()))
    print("share with A = the reference (unsteered / winner):", T.a_is.isin(["unsteered", "winner"]).groupby(T.set).mean().round(3).to_dict())
    print(f"wrote {OUT}/comparisons.jsonl")


if __name__ == "__main__":
    main()
