"""Data for the LitBench feature explorer page: one record per feature, for the probe's 100 strongest features.

    PYTHONPATH=src .venv/bin/python src/litbench_explorer.py

Collects what the other scripts wrote: weights and sets (litbench_probe_groups.py), themes (litbench_themes.py),
firing spots and linked words (litbench_feature_spots.py, litbench_feature_words.py), each feature with and
without line breaks (litbench_flat.py), and its effect in each fifth of a story (litbench_endings.py).
Writes results/litbench_features/explorer/features.json (one feature per line) and summary.json.
"""
import json
import os

import numpy as np
import pandas as pd

from litbench_themes import THEMES
from probe_litbench import DATA, RES, load_pairs

OUT = f"{RES}/litbench_features"
FCACHE = f"{DATA}/cache/litbench_flat"


def main():
    os.makedirs(f"{OUT}/explorer", exist_ok=True)
    P, S, _ = load_pairs()
    te = P[P.split == "test"]
    mem = pd.read_csv(f"{RES}/litbench_families/probe_group_members.csv")
    sets = {int(k): v["short"] for k, v in json.load(open(f"{RES}/litbench_families/probe_group_names.json")).items() if k.isdigit()}
    theme_of = {f: name for name, (_, fs) in THEMES.items() for f in fs}
    fa = pd.read_csv(f"{RES}/litbench_probe/features_all.csv").set_index("feature")
    bp = pd.read_csv(f"{RES}/litbench_structure/features_by_part.csv").set_index("feature")
    shift = pd.read_csv(f"{RES}/litbench_flat/feature_shift.csv").set_index("feature")
    flat_rank = shift.weight_flat.abs().rank(ascending=False)
    words = pd.read_csv(f"{OUT}/words.csv")
    spots = json.load(open(f"{OUT}/spots.json"))
    desc = {}
    for p in [f"{RES}/feature_families/descriptions.json", f"{RES}/litbench_probe/descriptions.json", f"{RES}/litbench_families/descriptions.json"]:
        desc.update(json.load(open(p)))
    ids = mem.feature.to_numpy()
    at = {k: i for i, k in enumerate(open(f"{FCACHE}/keys.txt").read().split())}
    fc, fr = te.chosen_key.map(at).to_numpy(), te.rejected_key.map(at).to_numpy()
    Fl = np.asarray(np.load(f"{FCACHE}/whole_mean.npy", mmap_mode="r")[:, ids], np.float32)
    d = Fl[fc] - Fl[fr]
    flat_share = (d > 0).sum(0) / np.maximum((d != 0).sum(0), 1)
    num = lambda x, n=3: None if x is None or pd.isna(x) else round(float(x), n)
    recs = []
    for j, m in enumerate(mem.itertuples(index=False)):
        f = int(m.feature)
        w = words[words.feature == f]
        recs.append(dict(
            id=f, rank=int(m.rank), weight=num(m.weight, 4), side="winner" if m.weight > 0 else "loser",
            set=sets[int(m.group)], theme=theme_of.get(f),
            fires=num(fa.fires_in.get(f)), fires_flat=num(shift.fires_in_flat.get(f)),
            more=num(fa.winner_has_more_test.get(f)), more_flat=num(flat_share[j]),
            flat_rank=None if pd.isna(flat_rank.get(f)) else int(flat_rank.get(f)),
            parts=[num(bp.loc[f, f"test_part{p}"]) for p in range(1, 6)],
            words_more=[[r.token, num(r.rho, 2)] for r in w[w.rho > 0].sort_values("rho", ascending=False).head(12).itertuples()],
            words_less=[[r.token, num(r.rho, 2)] for r in w[w.rho < 0].sort_values("rho").head(6).itertuples()],
            stories=[dict(tokens=s["tokens"], share=s["share_of_tokens_firing"], spots=[[q["value"], q["text"]] for q in s["spots"]])
                     for s in spots.get(str(f), [])],
            auto=(desc.get(str(f), {}).get("description") or "").strip()))
    with open(f"{OUT}/explorer/features.json", "w") as fh:
        fh.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n]\n")
    th = pd.read_csv(f"{OUT}/themes.csv")
    tj = json.load(open(f"{OUT}/themes.json"))
    top = pd.read_csv(f"{RES}/litbench_families/top_n.csv")
    summary = dict(
        test_pairs=int(len(te)), features_in_probe=int(top.features.max()),
        accuracy_all=num(top[top.features == top.features.max()].test_accuracy.iloc[0], 4),
        accuracy_top100=num(top[top.features == 100].test_accuracy.iloc[0], 4),
        accuracy_themes=num(tj["original"]["probe_on_theme_scores"]["accuracy"], 4),
        accuracy_themes_flat=num(tj["flat"]["probe_on_theme_scores"]["accuracy"], 4),
        themes=[dict(name=r.theme, fires_on=r.fires_on, features=[int(x) for x in r.members.split()], more=num(r.winner_has_more, 4), low=num(r.low, 4),
                     high=num(r.high, 4), more_flat=num(r.winner_has_more_no_line_breaks, 4)) for r in th.itertuples()])
    json.dump(summary, open(f"{OUT}/explorer/summary.json", "w"), ensure_ascii=False, indent=1)
    print(len(recs), "features |", os.path.getsize(f"{OUT}/explorer/features.json") // 1024, "KB |", sum(r["theme"] is not None for r in recs), "in a theme")
    print(json.dumps(recs[1], ensure_ascii=False)[:900])


if __name__ == "__main__":
    main()
