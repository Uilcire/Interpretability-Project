"""Held-out HANNA baselines. Writes results/hanna_baselines.json and .csv."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FEATURES, HANNA_CRITERIA as C, SEED, load_hanna, score_hanna as score, spearman

d = load_hanna()


def fit_predict(train, test, y, cols):
    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train[cols], train[y])
    return m.predict(test[cols])


def source_predict(train, test, y):
    means = train.groupby("Model")[y].mean()
    return test.Model.map(means).to_numpy()


MODELS = {"length": lambda tr, te, y: fit_predict(tr, te, y, ["log_words"]),
          "length+sent+read": lambda tr, te, y: fit_predict(tr, te, y, FEATURES),
          "source_identity": source_predict}


rows, full = [], {}
train, test = d[d.split == "train"], d[d.split == "test"]
oof = {name: {y: np.zeros(len(d)) for y in C} for name in MODELS}
for tr, te in GroupKFold(5).split(d, groups=d.Prompt):
    for name, fn in MODELS.items():
        for y in C:
            oof[name][y][te] = fn(d.iloc[tr], d.iloc[te], y)
for name, fn in MODELS.items():
    for y in C:
        for ev, frame, pred in [("test_15_prompts", test, fn(train, test, y)), ("cv_96_prompts", d, oof[name][y])]:
            s = score(frame, np.asarray(pred), y)
            full.setdefault(ev, {}).setdefault(name, {})[y] = s
            for view in ["all", "system", "human"]:
                if name == "source_identity" and view != "all":
                    continue
                rows.append(dict(eval=ev, model=name, criterion=y, view=view, n=s[view]["n"], spearman=round(s[view]["spearman"], 3), ci_low=round(s[view]["ci95"][0], 3), ci_high=round(s[view]["ci95"][1], 3)))
            if name != "source_identity":
                rows.append(dict(eval=ev, model=name, criterion=y, view="system_within_prompt", n=int((~frame.is_human).sum()), spearman=round(s["system_within_prompt"], 3)))

# Sanity checks
rng = np.random.default_rng(SEED)
shuffled = d.copy()
null = []
for _ in range(20):
    shuffled["y"] = rng.permutation(d.Engagement.to_numpy())
    null.append(spearman(fit_predict(train.assign(y=shuffled.loc[train.index, "y"]), test, "y", FEATURES), shuffled.loc[test.index, "y"].to_numpy()))
checks = {
    "shuffled_label_mean_spearman": float(np.mean(null)),
    "word_count_human_median": float(d[d.is_human].words.median()),
    "word_count_system_median": float(d[~d.is_human].words.median()),
    "feature_means_by_group": d.groupby("is_human")[FEATURES].mean().round(3).to_dict(),
    "length_coef_sign_engagement_train": float(np.sign(np.polyfit(train.log_words, train.Engagement, 1)[0])),
}
pd.DataFrame(rows).to_csv("results/hanna_baselines.csv", index=False)
json.dump({"checks": checks, "scores": full}, open("results/hanna_baselines.json", "w"), indent=1)
print(json.dumps(checks, indent=1))
t = pd.DataFrame(rows)
for ev in ["test_15_prompts", "cv_96_prompts"]:
    print(ev)
    for view in ["all", "system", "human", "system_within_prompt"]:
        print(" ", view)
        print(t[(t["eval"] == ev) & (t["view"] == view)].pivot(index="model", columns="criterion", values="spearman")[C].to_string())
