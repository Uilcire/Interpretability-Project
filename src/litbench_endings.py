"""Is the last fifth of a story the most predictive because of the ending, or because of notes authors add there?

    PYTHONPATH=src .venv/bin/python src/litbench_endings.py

Run litbench_structure.py first. Two checks:
  1  A much wider net for author notes (thanks, feedback, "part 2", links, any talk about writing or posting),
     applied to the first and last fifth of each story's words. The probes are then scored again on the test
     pairs in which neither story is caught.
  2  For every SAE feature and each fifth, in what share of pairs the winner has more of it (no model).
     Features whose link to winning is specific to the last fifth are listed and described.
Writes results/litbench_structure/endings.json, features_by_part.csv and ending_features.txt.
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd

import probe_litbench as pl
from common import cluster_ci
from litbench_top_features import compact, fetch
from probe_litbench import CACHE, RES, acc, design, load_pairs

OUT, PROBE = f"{RES}/litbench_structure", f"{RES}/litbench_probe"
WIDE = re.compile(r"(?i)\bedit(ed|s)?\b|\bthanks?\b|thank you|feedback|critici[sz]|critique|\bcc\b|constructive|upvote|\bgold\b|reddit|\br/\w+|subreddit|\bsub\b"
                  r"|\bprompt|\bpart\s*(\d|one|two|three|i{1,3})\b|continued|\btbc\b|first (post|time|story|attempt)|hope you|enjoy|let me know|\bmobile\b|typo|grammar"
                  r"|\bwrit(e|es|ing|ten)\b|\bwrote\b|\bstor(y|ies)\b|\bread(s|ing|ers?)?\b|\bcomments?\b|\bpost(s|ed|ing)?\b|\bauthor|https?:|www\.|\[|\]|^\s*(\*\*\*+|---+|___+)\s*$", re.M)


def fifth(t, which):
    w = t.split(" ")
    k = max(1, len(w) // 5)
    return " ".join(w[:k] if which == "first" else w[-k:])


def main():
    P, S, _ = load_pairs()
    raw = pd.read_parquet("data/litbench/train.parquet")
    pk = pd.read_csv(f"{pl.SRC}/pairs_keys.csv")
    d = raw.iloc[pk.row.to_numpy()]
    texts = pd.concat([d.chosen_story.set_axis(pk.chosen_key), d.rejected_story.set_axis(pk.rejected_key)])
    texts = texts[~texts.index.duplicated()].reindex(S.key).fillna("")
    end = texts.map(lambda t: bool(WIDE.search(fifth(t, "last")))).to_numpy()
    start = texts.map(lambda t: bool(WIDE.search(fifth(t, "first")))).to_numpy()
    te = P[P.split == "test"]
    c, r, g = te.c.to_numpy(), te.r.to_numpy(), te.group.to_numpy()
    sub = {"all test pairs": np.ones(len(te), bool), "no note-like text in either story's last fifth": ~(end[c] | end[r]),
           "none in the first or last fifth of either story": ~(end[c] | end[r] | start[c] | start[r])}
    sc = pd.read_csv(f"{OUT}/scores.csv").merge(pd.read_csv(f"{PROBE}/scores.csv")[["key", "sae_mean", "sae_middle", "dense"]], on="key")
    assert sc.key.tolist() == S.key.tolist()
    out = {"stories caught by the wide net": {"last fifth": float(end[np.union1d(c, r)].mean()), "first fifth": float(start[np.union1d(c, r)].mean())},
           "pairs where only the winner is caught in the last fifth": float((end[c] & ~end[r]).mean()), "pairs where only the loser is": float((~end[c] & end[r]).mean())}
    print(json.dumps(out, indent=1))
    models = [f"part {p} alone" for p in range(1, 6)] + ["sae_middle", "sae_mean", "dense"]
    print(f"{'':26s}" + " | ".join(f"{k[:38]:>38s} (n={v.sum()})" for k, v in sub.items()))
    for m in models:
        mg = sc[m].to_numpy()[c] - sc[m].to_numpy()[r]
        out[m] = {k: {"n": int(v.sum()), "accuracy": acc(mg[v]), "ci95": cluster_ci(g[v], lambda i: acc(mg[v][i]))} for k, v in sub.items()}
        print(f"{m:26s}" + " | ".join(f"{out[m][k]['accuracy']:.3f} [{out[m][k]['ci95'][0]:.3f}, {out[m][k]['ci95'][1]:.3f}]".rjust(46) for k in sub))
    json.dump(out, open(f"{OUT}/endings.json", "w"), indent=1)

    # check 2: each feature, each fifth, no model
    keep = np.load(f"{PROBE}/weights_sae_mean.npz")["keep"]
    tr = P[P.split == "train"]
    tc, trr = tr.c.to_numpy(), tr.r.to_numpy()
    T = pd.DataFrame({"feature": keep})
    for p in range(1, 6):
        A = design(f"part{p}", CACHE, keep)
        share, tied, tshare = np.zeros(len(keep)), np.zeros(len(keep)), np.zeros(len(keep))
        for j in range(0, len(keep), 1024):
            dd = A[tc, j:j + 1024] - A[trr, j:j + 1024]
            share[j:j + 1024], tied[j:j + 1024] = (dd > 0).sum(0) / np.maximum((dd != 0).sum(0), 1), (dd == 0).mean(0)
            dd = A[c, j:j + 1024] - A[r, j:j + 1024]
            tshare[j:j + 1024] = (dd > 0).sum(0) / np.maximum((dd != 0).sum(0), 1)
        T[f"train_part{p}"], T[f"tied_part{p}"], T[f"test_part{p}"] = share, tied, tshare
        del A
    T["ending_minus_rest"] = T.train_part5 - T[[f"train_part{p}" for p in range(1, 5)]].mean(1)
    T["ending_minus_rest_test"] = T.test_part5 - T[[f"test_part{p}" for p in range(1, 5)]].mean(1)
    T.to_csv(f"{OUT}/features_by_part.csv", index=False)
    common = T[T.tied_part5 < 0.7]
    picks = {"winner has more at the end, more so than earlier": common.nlargest(20, "ending_minus_rest"),
             "loser has more at the end, more so than earlier": common.nsmallest(20, "ending_minus_rest"),
             "winner has more in the last fifth": common.nlargest(20, "train_part5"), "loser has more in the last fifth": common.nsmallest(20, "train_part5")}
    path = f"{PROBE}/descriptions.json"
    desc = json.load(open(path)) if os.path.exists(path) else {}
    for fid in dict.fromkeys(str(f) for t in picks.values() for f in t.feature):
        if fid not in desc:
            rec = fetch(fid)
            desc[fid] = compact(rec) if rec else dict(description="(no answer from Neuronpedia)", examples=[])
            time.sleep(0.15)
    json.dump(desc, open(path, "w"), ensure_ascii=False, indent=0)
    with open(f"{OUT}/ending_features.txt", "w") as f:
        for title, t in picks.items():
            f.write(f"\n=== {title} ===  (share of pairs in which the winner has more, by fifth: training pairs | test pairs)\n")
            for q in t.itertuples():
                dsc = desc[str(q.feature)]
                f.write(f"{q.feature:6d}  " + " ".join(f"{getattr(q, f'train_part{p}'):.3f}" for p in range(1, 6)) + "  |  " + " ".join(f"{getattr(q, f'test_part{p}'):.3f}" for p in range(1, 6))
                        + f"\n        {dsc['description'][:150]}\n" + "".join(f"        e.g. {e}\n" for e in dsc["examples"][:2]))
    print("correlation of ending_minus_rest between training and test pairs:", round(float(np.corrcoef(T.ending_minus_rest, T.ending_minus_rest_test)[0, 1]), 3))
    print(open(f"{OUT}/ending_features.txt").read())


if __name__ == "__main__":
    main()
