"""Build prompt-level splits for HANNA and LitBench-Train. Writes files to splits/."""
import json
import re

import numpy as np
import pandas as pd

from common import SEED

rng = np.random.default_rng(SEED)

# HANNA: 67 train, 14 validation, 15 test prompts, as in the project draft.
h = pd.read_csv("data/hanna/annotations.csv")
prompts = np.array(sorted(h.Prompt.unique()))
rng.shuffle(prompts)
hs = {"train": prompts[:67].tolist(), "val": prompts[67:81].tolist(), "test": prompts[81:].tolist()}
story_split = h.drop_duplicates("Story ID").assign(split=lambda x: x.Prompt.map({p: k for k, v in hs.items() for p in v}))[["Story ID", "Prompt", "Model", "split"]]
story_split.to_csv("splits/hanna_stories.csv", index=False)
assert story_split.groupby("Prompt").split.nunique().max() == 1
assert len(story_split) == 1056

# LitBench: shuffle, drop duplicate pairs, group by normalized prompt AND shared stories.
d = pd.read_parquet("data/litbench/train.parquet")
n0 = len(d)
d["row"] = np.arange(n0)
d = d.drop_duplicates(["chosen_story", "rejected_story"]).sample(frac=1, random_state=SEED).reset_index(drop=True)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"^\s*\[[^\]]{1,8}\]\s*", "", s.lower())).strip()
d["prompt_key"] = d.prompt.map(norm)

parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    parent[find(a)] = find(b)
for p, c, r in zip(d.prompt_key, d.chosen_story, d.rejected_story):
    union(("p", p), ("s", c))
    union(("p", p), ("s", r))
d["group"] = [find(("p", p)) for p in d.prompt_key]
d["group"] = pd.factorize(d.group.astype(str))[0]

# Assign whole groups until each split reaches its pair quota (80/10/10).
sizes = d.groupby("group").size().sample(frac=1, random_state=SEED)
target = {"val": 0.1 * len(d), "test": 0.1 * len(d)}
assign, have = {}, {"val": 0, "test": 0}
for g, k in sizes.items():
    choice = next((s for s in ["val", "test"] if have[s] + k <= target[s]), "train")
    assign[g] = choice
    if choice != "train":
        have[choice] += k
d["split"] = d.group.map(assign)

def stories(s):
    x = d[d.split == s]
    return set(x.chosen_story) | set(x.rejected_story)
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not stories(a) & stories(b), (a, b)
    assert not set(d[d.split == a].prompt_key) & set(d[d.split == b].prompt_key), (a, b)
assert d.groupby("group").split.nunique().max() == 1

d[["row", "group", "split"]].to_csv("splits/litbench_pairs.csv", index=False)
summary = {
    "seed": SEED,
    "hanna": {k: {"prompts": len(v), "stories": int((story_split.split == k).sum())} for k, v in hs.items()},
    "litbench": {
        "pairs_in_file": n0, "duplicate_pairs_removed": n0 - len(d), "groups": int(d.group.nunique()),
        **{k: {"pairs": int((d.split == k).sum()), "groups": int(d[d.split == k].group.nunique()), "stories": len(stories(k))} for k in ["train", "val", "test"]},
        "largest_group_pairs": int(sizes.max()),
    },
}
json.dump(summary, open("splits/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
