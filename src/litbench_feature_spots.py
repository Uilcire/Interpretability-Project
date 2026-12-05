"""Where the probe's strongest features fire inside LitBench stories, word by word.

    PYTHONPATH=src .venv/bin/python src/litbench_feature_spots.py [number of features, default 100]

The saved features are pooled over a story, so they cannot show which words a feature reacts to. For each of the
probe's strongest features (results/litbench_families/probe_group_members.csv) this script takes the short training
stories in which the feature is strongest and asks Neuronpedia's public activation endpoint for the feature's
value at every token. The endpoint runs the same Gemma 2 2B and Gemma Scope SAE; it accepts about 550 tokens, so
only stories of 150 to 420 tokens are used and each is sent whole, as the model read it in our run.
The largest value is compared with the one stored for the story. Only training stories are read.

This sends the text of public LitBench stories to neuronpedia.org. Everything fetched is cached.
Writes results/litbench_features/spots.json and spots.txt.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from litbench_features import story_key
from probe_litbench import CACHE, RES, load_pairs

OUT = f"{RES}/litbench_features"
REQ = f"{OUT}/cache"
MODEL, SOURCE = "gemma-2-2b", "12-gemmascope-res-16k"
N_STORIES, N_SPOTS, MIN_TOK, MAX_TOK, MAX_CHARS = 3, 4, 150, 420, 2000


def activation(fid, key, text):
    """Tokens and the feature's value at each, cached. None if the endpoint keeps refusing."""
    path = f"{REQ}/act_{fid}_{key[:12]}.json"
    if os.path.exists(path):
        return json.load(open(path))
    req = f"{REQ}/req.json"
    json.dump({"feature": {"modelId": MODEL, "source": SOURCE, "index": str(fid)}, "customText": text}, open(req, "w"))
    for attempt in range(3):
        r = subprocess.run(["curl", "-s", "-m", "90", "-w", "\n%{http_code}", "-X", "POST", "-H", "Content-Type: application/json",
                            "--data", f"@{req}", "https://www.neuronpedia.org/api/activation/new"], capture_output=True, text=True)
        body, _, code = r.stdout.rpartition("\n")
        if code == "200":
            d = json.loads(body)
            json.dump({"tokens": d["tokens"], "values": d["values"]}, open(path, "w"))
            time.sleep(0.5)
            return d
        time.sleep(5 * (attempt + 1))
    print(f"  no answer for feature {fid}, story {key[:8]} (last code {code})", flush=True)
    return None


def spots(tokens, values):
    """The strongest firing positions, at least 12 tokens apart, each with its context."""
    out, used = [], []
    for j in np.argsort(-values):
        if values[j] <= 0 or len(out) == N_SPOTS:
            break
        if any(abs(j - u) < 12 for u in used):
            continue
        used.append(j)
        ctx = "".join(tokens[max(0, j - 14):j]) + "[[" + tokens[j] + "]]" + "".join(tokens[j + 1:j + 7])
        out.append(dict(value=round(float(values[j]), 1), text=ctx.replace("\n", "⏎")))
    return out


def main(n_features=100):
    os.makedirs(REQ, exist_ok=True)
    P, S, _ = load_pairs()
    mem = pd.read_csv(f"{RES}/litbench_families/probe_group_members.csv").head(n_features)
    n_tok = np.load(f"{CACHE}/n_tokens.npy")
    tr_rows = np.flatnonzero((S.split == "train").to_numpy() & (n_tok >= MIN_TOK) & (n_tok <= MAX_TOK))
    wm, wx = np.load(f"{CACHE}/whole_mean.npy", mmap_mode="r"), np.load(f"{CACHE}/whole_max.npy", mmap_mode="r")
    raw = pd.read_parquet("data/litbench/train.parquet", columns=["chosen_story", "rejected_story"])
    want = set(S.key.to_numpy()[tr_rows])
    text = {}
    for t in pd.unique(pd.concat([raw.chosen_story, raw.rejected_story])):
        k = story_key(t)
        if k in want and len(t) <= MAX_CHARS:
            text[k] = t
    del raw
    tr_rows = np.array([i for i in tr_rows if S.key.iat[i] in text])
    print(f"{len(tr_rows)} short training stories to choose from", flush=True)
    A = np.asarray(wm[np.sort(tr_rows)][:, mem.feature.to_numpy()], np.float32)        # rows in sorted order
    srt = np.sort(tr_rows)
    out, fails = {}, 0
    for round_ in range(N_STORIES):                      # one story for every feature first, then a second, ...
        for j, f in enumerate(mem.itertuples(index=False)):
            row = srt[np.argsort(-A[:, j])[round_]]
            key = S.key.iat[row]
            d = activation(int(f.feature), key, text[key])
            if d is None:
                fails += 1
                if fails >= 8:
                    print("the endpoint keeps refusing; stopping here, what was fetched is kept", flush=True)
                    break
                continue
            fails = 0
            tokens, values = d["tokens"], np.array(d["values"], float)
            if tokens and tokens[0] == "<bos>":
                tokens, values = tokens[1:], values[1:]
            stored = float(np.expm1(np.float32(wx[row, int(f.feature)])))
            out.setdefault(str(int(f.feature)), []).append(dict(
                story=key, tokens=len(tokens), share_of_tokens_firing=round(float((values > 0).mean()), 3),
                max_here=round(float(values.max()), 2), max_stored=round(stored, 2), spots=spots(tokens, values)))
        else:
            json.dump(out, open(f"{OUT}/spots.json", "w"), indent=0)
            print(f"round {round_ + 1} of {N_STORIES} done: {sum(len(v) for v in out.values())} stories fetched", flush=True)
            continue
        break
    json.dump(out, open(f"{OUT}/spots.json", "w"), indent=0)
    lines = []
    for f in mem.itertuples(index=False):
        lines.append(f"\n=== #{f.rank} feature {f.feature} | weight {f.weight:+.3f} | set {f.group}")
        for s in out.get(str(int(f.feature)), []):
            lines.append(f"  story {s['story'][:8]}: fires on {s['share_of_tokens_firing']:.0%} of {s['tokens']} tokens | max {s['max_here']} (stored {s['max_stored']})")
            lines += [f"     {q['value']:5.1f}  {q['text']}" for q in s["spots"]]
    open(f"{OUT}/spots.txt", "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/spots.txt")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
