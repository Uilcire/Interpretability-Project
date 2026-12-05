"""A page that shows the score over every token of a few LitBench test pairs.

    PYTHONPATH=src .venv/bin/python src/litbench_token_viewer.py

Writes results/litbench_tokens/token_viewer.html, one file with everything inside. Open it in a browser.
For each pair the winner and the loser stand side by side. Every token is tinted by how much it pushes the
story's score up or down, and pointing at a token lists the features behind it. Twelve pairs are shown: four
where the probe is clearly right, three where it is right by a little, three where it is wrong, and two where
the winner ends with a note to readers.

The page holds the full text of 24 stories from the public LitBench data, so it is kept as a local file.
"""
import json
import os

import numpy as np
import pandas as pd

from litbench_themes import THEMES
from litbench_tokens import DATA, OUT, read_tokens, note_starts

MIN_TOK, MAX_TOK, TOP = 200, 800, 4       # stories of this length only, to keep the page light; features kept per token


def main():
    T = read_tokens()
    ptr, n = T["ptr"], T["n"]
    mu_s, mu_d = float(T["sae"].mean(dtype=np.float64)), float(T["dense"].mean(dtype=np.float64))
    cut = note_starts(T)
    at = {k: i for i, k in enumerate(T["keys"])}
    P = pd.read_csv(f"{DATA}/features/litbench_L12_16k_slices/pairs_keys.csv")
    P = P[(P.split == "test") & P.chosen_key.isin(at) & P.rejected_key.isin(at)].reset_index(drop=True)
    raw = pd.read_parquet("data/litbench/train.parquet", columns=["prompt", "chosen_upvotes", "rejected_upvotes"]).iloc[P.row.to_numpy()].reset_index(drop=True)
    c, r = P.chosen_key.map(at).to_numpy(), P.rejected_key.map(at).to_numpy()
    story_mean = np.add.reduceat(T["sae"].astype(np.float64), ptr[:-1]) / n - mu_s
    margin = story_mean[c] - story_mean[r]
    ok = (n[c] >= MIN_TOK) & (n[c] <= MAX_TOK) & (n[r] >= MIN_TOK) & (n[r] <= MAX_TOK)
    noted = cut < n
    plain = ok & ~noted[c] & ~noted[r]

    chosen, used = [], set()

    def take(order, k, label):
        got = 0
        for i in order:
            if P.group[i] in used or c[i] in {x[0] for x in chosen} or r[i] in {x[1] for x in chosen}:
                continue
            used.add(P.group[i]); chosen.append((int(c[i]), int(r[i]), int(i), label)); got += 1
            if got == k:
                break

    idx = np.flatnonzero(plain)
    take(idx[np.argsort(-margin[idx])], 4, "probe clearly right")
    right = idx[margin[idx] > 0]
    med = np.median(margin[right])
    take(right[np.argsort(np.abs(margin[right] - med))], 3, "probe right by a typical margin")
    take(idx[np.argsort(margin[idx])], 3, "probe wrong")
    with_note = np.flatnonzero(ok & noted[c] & ~noted[r] & (margin > 0))
    take(with_note[np.argsort(-(n - cut)[c[with_note]])], 2, "winner ends with a note to readers")

    theme_of = {f: name for name, (_, fs) in THEMES.items() for f in fs}
    vocab, tid = np.unique(T["words"].astype(str), return_inverse=True)
    flat_idx, flat_tid = T["top_idx"].ravel(), np.repeat(tid, T["top_idx"].shape[1])

    def fires_on(f, k=5):
        t = flat_tid[flat_idx == f]
        cnts = np.bincount(t, minlength=len(vocab))
        top = np.argsort(-cnts)[:k]
        return [[str(vocab[i]).replace("▁", " ").replace("\n", "↵"), round(100 * cnts[i] / max(len(t), 1))] for i in top if cnts[i] > 0]

    def story(s):
        a, b = ptr[s], ptr[s + 1]
        order = np.argsort(-np.abs(T["top_val"][a:b]), axis=1)[:, :TOP]
        return {"key": T["keys"][s][:8], "n": int(n[s]), "cut": int(cut[s]),
                "tok": [w.replace("▁", " ") for w in T["words"][a:b]],
                "sae": np.round(T["sae"][a:b].astype(np.float64) - mu_s, 2).tolist(),
                "dense": np.round(T["dense"][a:b].astype(np.float64) - mu_d, 2).tolist(),
                "themes": np.round(T["themes"][a:b].astype(np.float64), 2).tolist(),
                "fi": np.take_along_axis(T["top_idx"][a:b], order, 1).astype(int).tolist(),
                "fv": np.round(np.take_along_axis(T["top_val"][a:b], order, 1).astype(np.float64), 1).tolist()}

    pairs, feats = [], set()
    for ci, ri, i, label in chosen:
        w, l = story(ci), story(ri)
        for st in (w, l):
            feats.update(f for row in st["fi"] for f in row)
        pairs.append({"label": label, "prompt": str(raw.prompt[i]), "up": [int(raw.chosen_upvotes[i]), int(raw.rejected_upvotes[i])], "stories": [w, l]})
    info = {int(f): {"theme": theme_of.get(int(f), ""), "on": fires_on(f)} for f in sorted(feats)}
    scale = json.load(open(f"{OUT}/results.json"))["scale"]       # written by litbench_tokens.py
    facts = {"sd_tok": scale["sd_over_tokens"]["sae"], "gap": scale["mean_gap_winner_minus_loser"]["sae"]}
    data = {"pairs": pairs, "features": info, "themes": list(THEMES), "facts": facts}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = open(os.path.join(os.path.dirname(__file__), "token_viewer_template.html"), encoding="utf-8").read().replace("/*DATA*/null", blob)
    open(f"{OUT}/token_viewer.html", "w", encoding="utf-8").write(html)
    print(f"{len(pairs)} pairs, {len(info)} features, {len(html) / 1e6:.1f} MB -> {OUT}/token_viewer.html")
    for p in pairs:
        print(f"  {p['label']}: {p['stories'][0]['n']} vs {p['stories'][1]['n']} tokens, upvotes {p['up']}")


if __name__ == "__main__":
    main()
