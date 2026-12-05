"""What the LitBench probe looks at: its strongest SAE features, each checked on its own and described.

    PYTHONPATH=src .venv/bin/python src/litbench_top_features.py

For every kept SAE feature it computes, without any model, in what share of pairs the winner has more of the
feature than the loser (training pairs to rank, test pairs to confirm). It then lists the features with the
largest probe weights and the features that separate winners from losers best on their own, with
Neuronpedia's description of each (needs internet access; answers are cached) and the HANNA family each
belongs to. Writes results/litbench_probe/features_described.csv and features_described.txt.
"""
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

from probe_litbench import CACHE, OUT, load_pairs

N_TOP = 30
URL = "https://www.neuronpedia.org/api/feature/gemma-2-2b/12-gemmascope-res-16k"


def fetch(fid):
    """Neuronpedia record for one feature, via curl (this Python build lacks root certificates). As in family_descriptions.py."""
    for attempt in range(3):
        r = subprocess.run(["curl", "-s", "-m", "60", "-w", "\n%{http_code}", f"{URL}/{fid}"], capture_output=True, text=True)
        body, _, code = r.stdout.rpartition("\n")
        if code == "200":
            return json.loads(body)
        time.sleep(2 * (attempt + 1))
    return None


def compact(rec):
    examples, seen = [], set()
    for a in rec.get("activations") or []:
        i, t = a["maxValueTokenIndex"], a["tokens"]
        ctx = ("".join(t[max(0, i - 8):i]) + "[[" + t[i] + "]]" + "".join(t[i + 1:i + 4])).replace("▁", " ").replace("\n", "⏎").strip()
        if ctx not in seen:
            seen.add(ctx)
            examples.append(ctx)
    return dict(description="; ".join(e["description"] for e in rec.get("explanations") or []), examples=examples[:3])


def main():
    P, S, _ = load_pairs()
    W = np.load(f"{OUT}/weights_sae_mean.npz")
    keep, w = W["keep"], W["w"]
    wm = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r")
    tr_rows = np.flatnonzero((S.split == "train").to_numpy())
    fire = np.zeros(len(keep))
    share = {sp: np.zeros(len(keep)) for sp in ["train", "test"]}
    tied = np.zeros(len(keep))
    for j in range(0, len(keep), 1024):
        A = np.asarray(wm[:, keep[j:j + 1024]], np.float32)
        fire[j:j + 1024] = (A[tr_rows] > 0).mean(0)
        for sp in share:
            x = P[P.split == sp]
            d = A[x.c.to_numpy()] - A[x.r.to_numpy()]
            share[sp][j:j + 1024] = (d > 0).sum(0) / np.maximum((d != 0).sum(0), 1)   # among pairs where the two differ
            if sp == "train":
                tied[j:j + 1024] = (d == 0).mean(0)
    n_test = (P.split == "test").sum()
    T = pd.DataFrame({"feature": keep, "weight": w, "fires_in": fire, "pairs_tied": tied, "winner_has_more_train": share["train"], "winner_has_more_test": share["test"]})
    mem = pd.read_csv("results/feature_families/members.csv").set_index("feature").cofire_K10
    names = json.load(open("results/feature_families/names_K10.json"))
    T["hanna_family"] = [names[str(int(mem[f]))]["name"] if f in mem.index else "" for f in T.feature]
    T.to_csv(f"{OUT}/features_all.csv", index=False)

    common = T[T.pairs_tied < 0.5]            # for the model-free ranking: features present in most stories
    picks = {"largest positive weight": T.nlargest(N_TOP, "weight"), "largest negative weight": T.nsmallest(N_TOP, "weight"),
             "winner has more, on its own": common.nlargest(N_TOP, "winner_has_more_train"), "loser has more, on its own": common.nsmallest(N_TOP, "winner_has_more_train")}
    path = f"{OUT}/descriptions.json"
    desc = json.load(open(path)) if os.path.exists(path) else {}
    for fid in dict.fromkeys(str(f) for t in picks.values() for f in t.feature):
        if fid not in desc:
            rec = fetch(fid)
            desc[fid] = compact(rec) if rec else dict(description="(no answer from Neuronpedia)", examples=[])
            time.sleep(0.15)
    json.dump(desc, open(path, "w"), ensure_ascii=False, indent=0)
    rows = []
    with open(f"{OUT}/features_described.txt", "w") as out:
        for title, t in picks.items():
            out.write(f"\n=== {title} ===\n")
            for q in t.itertuples():
                d = desc[str(q.feature)]
                rows.append({"list": title, **q._asdict(), "description": d["description"], "examples": " | ".join(d["examples"])})
                out.write(f"{q.feature:6d}  weight {q.weight:+.4f}  fires in {q.fires_in:.2f}  winner has more: train {q.winner_has_more_train:.3f}, test {q.winner_has_more_test:.3f}"
                          f"  [{q.hanna_family}]\n        {d['description']}\n" + "".join(f"        e.g. {e}\n" for e in d["examples"]))
    pd.DataFrame(rows).drop(columns="Index").to_csv(f"{OUT}/features_described.csv", index=False)
    r = np.corrcoef(T.weight, T.winner_has_more_train - 0.5)[0, 1]
    print(f"{len(T)} features | correlation between probe weight and the model-free measure: {r:.2f}")
    print("model-free, test pairs: share of features with winner_has_more outside 0.5 +- 0.03:", float((np.abs(T.winner_has_more_test - 0.5) > 0.03).mean().round(3)), f"(test pairs {n_test})")
    print(open(f"{OUT}/features_described.txt").read())


if __name__ == "__main__":
    main()
