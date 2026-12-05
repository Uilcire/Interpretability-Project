"""Build the review page and the label table for the top Engagement features.

Reads  results/feature_labels/evidence.json (from feature_evidence.py)
       results/feature_labels/labels.json   (draft labels, keyed "<pooling>-<feature>")
Writes results/feature_labels/engagement_labels.html     (the review page)
       results/feature_labels/engagement_feature_labels.csv (one row per feature, for the report)

Run from the project root:  .venv/bin/python src/build_label_page.py
"""
import json

import pandas as pd

OUT = "results/feature_labels"
KINDS = {"narrative", "style", "proxy", "artifact", "word", "unclear"}

evidence = json.load(open(f"{OUT}/evidence.json"))
labels = json.load(open(f"{OUT}/labels.json"))

page, rows = [], []
for r in evidence:
    key = f"{r['pooling']}-{r['feature']}"
    lab = labels[key]
    assert lab["kind"] in KINDS and lab["confidence"] in {"high", "medium", "low"}, key
    page.append(dict(key=key, rank=r["rank"], feature=r["feature"], pooling=r["pooling"], weight=r["weight"], url=r["url"],
                     label=lab["label"], kind=lab["kind"], confidence=lab["confidence"], reason=lab["reason"],
                     stats={k: v for k, v in r["stats"].items() if k != "top20_sources"},
                     neuronpedia=dict(description=r["neuronpedia"]["description"], examples=r["neuronpedia"]["examples"][:3]),
                     stories=[dict(source=s["source"], engagement=s["engagement"], words=s["words"],
                                   share_of_tokens=s["share_of_tokens"], spots=s["spots"][:3]) for s in r["stories"]]))
    rows.append(dict(rank=r["rank"], feature=r["feature"], pooling=r["pooling"], weight=r["weight"],
                     draft_label=lab["label"], kind=lab["kind"], confidence=lab["confidence"], reason=lab["reason"],
                     neuronpedia_description="; ".join(r["neuronpedia"]["description"]), **r["stats"], url=r["url"]))

assert len(labels) == len(evidence), "labels.json and evidence.json list different features"
data = json.dumps(page, ensure_ascii=False).replace("<", "\\u003c")
html = open(f"{OUT}/page_template.html").read().replace("__DATA__", data)
open(f"{OUT}/engagement_labels.html", "w").write(html)
pd.DataFrame(rows).drop(columns=["top20_sources"]).to_csv(f"{OUT}/engagement_feature_labels.csv", index=False)
print("wrote the page", f"({len(html) / 1e3:.0f} kB)", "and the CSV for", len(rows), "features")
