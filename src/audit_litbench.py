"""Audit the full LitBench-Train file. Writes results/litbench_audit.json. Prints no story text."""
import json
import re

import numpy as np
import pandas as pd

d = pd.read_parquet("data/litbench/train.parquet")
n = len(d)
wc = lambda s: s.str.split().str.len().to_numpy()
cw, rw = wc(d.chosen_story), wc(d.rejected_story)
diff = cw - rw
gap_h = (d.chosen_timestamp - d.rejected_timestamp).dt.total_seconds().to_numpy() / 3600
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"^\s*\[[^\]]{1,8}\]\s*", "", s.lower())).strip()
d["prompt_key"] = d.prompt.map(norm)

out = {"pairs": n}
out["longer_wins"] = float((diff > 0).mean())
out["shorter_wins"] = float((diff < 0).mean())
out["ties"] = int((diff == 0).sum())
out["median_words"] = {"chosen": float(np.median(cw)), "rejected": float(np.median(rw))}
out["identical_pairs"] = int((d.chosen_story == d.rejected_story).sum())

out["timing"] = {
    "chosen_later": float((gap_h > 0).mean()),
    "same_time": int((gap_h == 0).sum()),
    "chosen_earlier": int((gap_h < 0).sum()),
    "median_gap_hours": float(np.median(gap_h)),
    "share_under_1h": float((gap_h < 1).mean()),
    "share_under_6h": float((gap_h < 6).mean()),
    "share_over_1y": float((gap_h > 8760).mean()),
}
gap = (d.chosen_upvotes - d.rejected_upvotes) / d.chosen_upvotes
out["filters"] = {
    "min_rejected_upvotes": int(d.rejected_upvotes.min()),
    "min_chosen_upvotes": int(d.chosen_upvotes.min()),
    "min_upvote_gap": float(gap.min()),
    "min_words": int(min(cw.min(), rw.min())),
    "max_words": int(max(cw.max(), rw.max())),
}

# Row order
edges = [0, 5000, 10000, 20000, 30000, 38000, n]
out["row_order"] = [
    {"rows": f"{a}-{b}", "median_abs_diff": float(np.median(np.abs(diff[a:b]))), "longer_wins": float((diff[a:b] > 0).mean())}
    for a, b in zip(edges, edges[1:])
]
blocks = [diff[i : i + 50] for i in range(0, n, 50)]
one_sided = [max((b > 0).mean(), (b < 0).mean()) >= 0.9 for b in blocks]
out["blocks_of_50_at_least_90pct_one_sided"] = float(np.mean(one_sided))
out["spearman_row_vs_abs_diff"] = float(pd.Series(np.arange(n)).corr(pd.Series(np.abs(diff)), method="spearman"))

# Repetition and leakage risks
stories = pd.concat([d.chosen_story, d.rejected_story])
out["unique_stories"] = int(stories.nunique())
out["unique_prompts_exact"] = int(d.prompt.nunique())
out["unique_prompts_normalized"] = int(d.prompt_key.nunique())
pp = d.groupby("prompt_key").size()
out["pairs_per_prompt"] = {"median": float(pp.median()), "max": int(pp.max()), "share_of_pairs_in_prompts_with_10plus": float(pp[pp >= 10].sum() / n)}
s_p = pd.concat([d[["chosen_story", "prompt_key"]].rename(columns={"chosen_story": "s"}), d[["rejected_story", "prompt_key"]].rename(columns={"rejected_story": "s"})])
per_story = s_p.groupby("s").prompt_key.nunique()
out["stories_under_multiple_prompts"] = int((per_story > 1).sum())
uses = stories.value_counts()
out["story_uses"] = {"median": float(uses.median()), "max": int(uses.max()), "share_used_once": float((uses == 1).mean())}
key = pd.Series(list(zip(d.chosen_story, d.rejected_story)))
rev = set(zip(d.rejected_story, d.chosen_story))
out["contradictory_pairs"] = int(key.map(lambda k: k in rev).sum())
out["duplicate_pairs"] = int(key.duplicated().sum())
y = d.chosen_timestamp.dt.year
out["years"] = {int(k): int(v) for k, v in y.value_counts().sort_index().items()}

# Text artifacts that a probe could learn
def rate(pat):
    return {"chosen": float(d.chosen_story.str.contains(pat, regex=True).mean()), "rejected": float(d.rejected_story.str.contains(pat, regex=True).mean())}
out["markers"] = {k: rate(p) for k, p in {
    "edit_note": r"(?i)\bedit\s*:", "markdown_emphasis": r"\*[^*\n]+\*", "link": r"https?://|\]\(", "horizontal_rule": r"(?m)^\s*(---+|\*\*\*+)\s*$",
    "reddit_ref": r"(?i)r/\w+|\breddit\b", "thanks_for_reading": r"(?i)thanks? (you )?for reading|first (post|time|story)|gold",
}.items()}

json.dump(out, open("results/litbench_audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
