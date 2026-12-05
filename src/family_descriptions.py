"""Fetch Neuronpedia's descriptions for the most central features of each family.

Reads  results/feature_families/families.csv (from feature_families.py)
Writes results/feature_families/descriptions.json: feature -> description and two strongest examples
       results/feature_families/families_described.txt: one block per family, for reading and naming

Only a compact record is kept per feature. Records already fetched are reused.
Run from the project root:  .venv/bin/python src/family_descriptions.py
"""
import json, os, subprocess, time

import pandas as pd

OUT = "results/feature_families"
URL = "https://www.neuronpedia.org/api/feature/gemma-2-2b/12-gemmascope-res-16k"
OLD = "results/feature_labels/cache"        # full records fetched earlier by feature_evidence.py
N_PER = {10: 15, 50: 0}                     # central features to describe per family, by family count


def fetch(fid):
    """Neuronpedia record for one feature, via curl (this Python build lacks root certificates)."""
    if os.path.exists(f"{OLD}/np_{fid}.json"):
        return json.load(open(f"{OLD}/np_{fid}.json"))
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
        ctx = ("".join(t[max(0, i - 8):i]) + "[[" + t[i] + "]]" + "".join(t[i + 1:i + 4])).replace("▁", " ").replace("\n", " ").strip()
        if ctx not in seen:
            seen.add(ctx)
            examples.append(ctx)
    return dict(description="; ".join(e["description"] for e in rec.get("explanations") or []), examples=examples[:2])


fam = pd.read_csv(f"{OUT}/families.csv")
path = f"{OUT}/descriptions.json"
desc = json.load(open(path)) if os.path.exists(path) else {}
want = []
for r in fam.itertuples():
    want += r.central_features.split()[:N_PER[r.K]]
todo = [f for f in dict.fromkeys(want) if f not in desc]
print(len(todo), "features to fetch", flush=True)
for n, fid in enumerate(todo):
    rec = fetch(fid)
    desc[fid] = compact(rec) if rec else dict(description="(no answer from Neuronpedia)", examples=[])
    if n % 25 == 24 or n == len(todo) - 1:
        json.dump(desc, open(path, "w"), ensure_ascii=False, indent=0)
        print(n + 1, "fetched", flush=True)
    time.sleep(0.15)

with open(f"{OUT}/families_described.txt", "w") as out:
    for r in fam.itertuples():
        out.write(f"\n=== {r.grouping} K={r.K} family {r.family}: {r.features} features | rho Engagement {r.rho_engagement:+.2f} (system {r.rho_engagement_system:+.2f}), "
                  f"leftover {r.rho_leftover:+.2f}, length {r.rho_log_words:+.2f}, human-system {r.human_minus_system_sd:+.2f} SD\n")
        out.write(f"    top 40 stories by source: {r.top40_sources} | top stories: {r.top_stories}\n")
        for fid in r.central_features.split()[:N_PER[r.K]]:
            e = desc[fid]
            out.write(f"    {fid:>6}  {e['description'][:90]:90s} | {' // '.join(e['examples'])[:110]}\n")
print("wrote", f"{OUT}/families_described.txt")
