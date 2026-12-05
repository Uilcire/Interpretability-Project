"""Describe the LitBench feature families, as material for naming them.

    PYTHONPATH=src .venv/bin/python src/litbench_family_descriptions.py            # K = 10, both groupings
    PYTHONPATH=src .venv/bin/python src/litbench_family_descriptions.py 50 cofire  # another size or one grouping

For each family of results/litbench_families/families.csv it lists the family's numbers, Neuronpedia's
description of its most central features (needs internet access; answers are cached in descriptions.json)
and the opening of its top training stories. Writes results/litbench_families/families_described_K<K>.txt.
"""
import json
import os
import sys

import pandas as pd

from litbench_features import story_key
from litbench_top_features import compact, fetch
from probe_litbench import RES

OUT = f"{RES}/litbench_families"


def main(K=10, groupings=("cofire", "within_prompt")):
    fam = pd.read_csv(f"{OUT}/families.csv")
    fam = fam[(fam.K == K) & fam.grouping.isin(groupings)]
    cache_path = f"{OUT}/descriptions.json"
    desc = {}
    for p in [f"{RES}/feature_families/descriptions.json", f"{RES}/litbench_probe/descriptions.json", cache_path]:
        if os.path.exists(p):
            desc.update(json.load(open(p)))
    want = sorted({f for row in fam.central_features for f in row.split()} - set(desc), key=int)
    for n, f in enumerate(want):
        rec = fetch(f)
        desc[f] = compact(rec) if rec else {"description": "(not fetched)", "examples": []}
        if n % 25 == 24 or n == len(want) - 1:
            json.dump(desc, open(cache_path, "w"), indent=0)
            print(f"fetched {n + 1} of {len(want)}", flush=True)
    raw = pd.read_parquet("data/litbench/train.parquet", columns=["chosen_story", "rejected_story"])
    need = {k for row in fam.top_stories for k in row.split()}
    text = {}
    for t in pd.unique(pd.concat([raw.chosen_story, raw.rejected_story])):
        k = story_key(t)
        if k in need:
            text[k] = t
    lines = []
    for _, q in fam.iterrows():
        lines.append(f"\n=== {q.grouping} K={K} family {q.family} | {q.features} features | winner has more in {q.winner_has_more_test:.1%} of test pairs "
                     f"[{q.test_low:.1%}, {q.test_high:.1%}] (train {q.winner_has_more_train:.1%}) | probe weight {q.probe_weight:+.3f} | rho with length {q.rho_log_tokens:+.2f}")
        for f in q.central_features.split():
            d = desc.get(f, {})
            lines.append(f"  {f:>6s}  {d.get('description', '').strip()[:150]}  | " + " / ".join(e[:60] for e in d.get("examples", [])[:2]))
        for k in q.top_stories.split()[:4]:
            lines.append("  story: " + " ".join(text.get(k, "").split())[:260])
    open(f"{OUT}/families_described_K{K}.txt", "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/families_described_K{K}.txt")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 10, tuple(a[1:]) or ("cofire", "within_prompt"))
