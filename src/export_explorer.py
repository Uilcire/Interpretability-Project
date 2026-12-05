"""Collect pilot checks, probe scores and per-story test predictions into results/explorer_data.json."""
import json

import numpy as np
import pandas as pd

from common import HANNA_CRITERIA as C, load_hanna

d = load_hanna()
F = np.load("data/features/hanna_L12_16k.npz")
pos = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"]).loc[d["Story ID"]].to_numpy()
POOL = {"mean": np.log1p(F["mean"][pos]), "max": np.log1p(F["max"][pos])}   # same transform as the probe
train = d.split.to_numpy() == "train"
human = d.is_human.to_numpy()

feat = pd.read_csv("results/hanna_engagement_features.csv")
cols = np.stack([POOL[p][:, i] for p, i in zip(feat.pooling, feat.feature)], 1)
mu, sd = cols[train].mean(0), cols[train].std(0)
z = (cols - mu) / sd
contrib = z * feat.weight.to_numpy()   # each feature's push on each story's prediction

features = []
for k, r in feat.iterrows():
    v = cols[:, k]
    features.append(dict(id=int(r.feature), pooling=r.pooling, weight=round(float(r.weight), 4),
                         active_share=round(float((v > 0).mean()), 3),
                         human_mean=round(float(v[human].mean()), 3), system_mean=round(float(v[~human].mean()), 3),
                         gap_sd=round(float((v[human].mean() - v[~human].mean()) / (v.std() or 1)), 2),
                         url=r.neuronpedia))

pred = pd.read_csv("results/hanna_engagement_test_predictions.csv").set_index("Story ID")
raw = pd.read_csv("data/hanna/annotations.csv")
ratings = raw.groupby("Story ID").Engagement.apply(list)
stories = []
for i in np.flatnonzero(d.split.to_numpy() == "test"):
    r = d.iloc[i]
    sid = int(r["Story ID"])
    c = contrib[i]
    top = np.argsort(-np.abs(c))[:10]
    stories.append(dict(id=sid, prompt=r.Prompt, source=r.Model, words=int(r.words), text=r.Story,
                        actual=round(float(r.Engagement), 3), ratings=[int(x) for x in ratings[sid]],
                        sae=round(float(pred.loc[sid, "sae_probe"]), 3), length=round(float(pred.loc[sid, "length"]), 3),
                        scores={c_: round(float(r[c_]), 3) for c_ in C},
                        push=[[int(k), round(float(c[k]), 4)] for k in top if c[k] != 0]))

res = pd.concat([pd.read_csv("results/hanna_baselines.csv"), pd.read_csv("results/hanna_probe.csv")], ignore_index=True)
res = res[res["view"].isin(["all", "system", "human"])].replace({np.nan: None})
pilot = json.load(open("data/features/pilot_report.json"))
probe = json.load(open("results/hanna_probe.json"))
sel = probe["scores"]["test_15_prompts"]["sae_probe"]["Engagement"]["selection"]

out = dict(pilot=pilot, features=features, stories=stories, results=res.to_dict("records"),
           selection=sel, shuffled=probe["shuffled_label_test_spearman"],
           diff=probe["diff_vs_length_test"]["sae_probe"]["Engagement"],
           intercept_note="Prediction = average training rating + sum of pushes from all nonzero features.")
json.dump(out, open("results/explorer_data.json", "w"))
print(len(stories), "test stories |", len(features), "nonzero features | selection", sel)
