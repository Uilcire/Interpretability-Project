"""Evidence for labelling the top Engagement features of the SAE probe.

For each of the TOP_N features with the largest absolute probe weight:
  1. Neuronpedia's automated description and its strongest examples (general text, not stories).
  2. Statistics on HANNA training stories: how often it fires, and how it relates to Engagement, length and source.
  3. The spots where it fires most strongly inside the three training stories with the highest pooled value.

Step 3 uses Neuronpedia's public activation endpoint, which runs the same Gemma 2 2B + Gemma Scope SAE.
It accepts roughly 550 tokens, so long stories are sent as overlapping windows; tokens in later windows
see at most CONTEXT characters of earlier text, so their values are approximate. Each story's rebuilt
max and mean are compared with the values stored in data/features/hanna_L12_16k.npz.

Only training stories are read, so the test set stays untouched. Everything fetched is cached.
Run from the project root:  PYTHONPATH=src .venv/bin/python src/feature_evidence.py
"""
import json, os, subprocess, time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import load_hanna

TOP_N, N_STORIES, N_SPOTS = 30, 3, 4
WINDOWS, CONTEXT = [1900, 1400, 1000, 700], 1000   # characters per request (tried in order), and of earlier text kept in later windows
MODEL, SOURCE = "gemma-2-2b", "12-gemmascope-res-16k"
OUT = "results/feature_labels"
CACHE = f"{OUT}/cache"
os.makedirs(CACHE, exist_ok=True)


def curl_json(path, args, tries=3):
    """Fetch JSON with curl (this Python build lacks root certificates), cached on disk. None if it keeps failing."""
    if os.path.exists(path):
        return json.load(open(path))
    for attempt in range(tries):
        r = subprocess.run(["curl", "-s", "-m", "90", "-w", "\n%{http_code}"] + args, capture_output=True, text=True)
        body, _, code = r.stdout.rpartition("\n")
        if code == "200":
            json.dump(json.loads(body), open(path, "w"))
            time.sleep(0.4)
            return json.loads(body)
        time.sleep(2 * (attempt + 1))
    return None


def describe(fid):
    d = curl_json(f"{CACHE}/np_{fid}.json", [f"https://www.neuronpedia.org/api/feature/{MODEL}/{SOURCE}/{fid}"])
    assert d is not None, f"Neuronpedia has no answer for feature {fid}"
    examples, seen = [], set()
    for a in d.get("activations") or []:
        i, t = a["maxValueTokenIndex"], a["tokens"]
        ctx = ("".join(t[max(0, i - 10):i]) + "[[" + t[i] + "]]" + "".join(t[i + 1:i + 5])).replace("▁", " ").replace("\n", " ")
        if ctx not in seen:
            seen.add(ctx)
            examples.append(dict(value=round(a["maxValue"], 1), text=ctx.strip()))
    return dict(description=[e["description"] for e in d.get("explanations") or []],
                max_act=d.get("maxActApprox"), frac_nonzero=d.get("frac_nonzero"),
                promotes=[s.replace("▁", " ") for s in (d.get("pos_str") or [])[:8]],
                examples=examples[:5])


def cut(text, pos, forward):
    """Move pos to the nearest space so no word is split."""
    if pos <= 0 or pos >= len(text):
        return max(0, min(pos, len(text)))
    step = 1 if forward else -1
    while 0 < pos < len(text) and text[pos] != " ":
        pos += step
    return pos


def token_values(fid, sid, text):
    """Per-token activations of one feature over a whole story, from overlapping windows.

    The endpoint rejects texts over roughly 550 tokens, so a window that fails is retried smaller."""
    tokens, values, approx, done, k = [], [], [], 0, 0
    while done < len(text):
        for size in WINDOWS:
            start = 0 if done == 0 else cut(text, done - min(CONTEXT, size // 2), True)
            end = len(text) if len(text) - start <= size else cut(text, start + size, False)
            if end <= done:                   # one very long word; give up on clean cuts
                end = min(len(text), done + size // 2)
            req = f"{CACHE}/req.json"
            json.dump({"feature": {"modelId": MODEL, "source": SOURCE, "index": str(fid)}, "customText": text[start:end]}, open(req, "w"))
            d = curl_json(f"{CACHE}/act_{fid}_{sid}_{k}_{size}.json",
                          ["-X", "POST", "-H", "Content-Type: application/json", "--data", f"@{req}",
                           "https://www.neuronpedia.org/api/activation/new"], tries=2)
            if d is not None:
                break
        else:
            raise RuntimeError(f"no window size worked for feature {fid}, story {sid}")
        assert "".join(d["tokens"]) == text[start:end], (fid, sid, k)
        pos = start
        for t, v in zip(d["tokens"], d["values"]):
            if pos >= done:
                tokens.append(t); values.append(float(v)); approx.append(start > 0)
            pos += len(t)
        done, k = end, k + 1
    return tokens, np.array(values), np.array(approx)


def spots(tokens, values):
    """The N_SPOTS strongest firing positions, at least 12 tokens apart, each with its context."""
    out, used = [], []
    for j in np.argsort(-values):
        if values[j] <= 0 or len(out) == N_SPOTS:
            break
        if any(abs(j - u) < 12 for u in used):
            continue
        used.append(j)
        ctx = "".join(tokens[max(0, j - 14):j]) + "[[" + tokens[j] + "]]" + "".join(tokens[j + 1:j + 7])
        out.append(dict(value=round(float(values[j]), 1), token_index=int(j), text=ctx.replace("\n", " ").strip()))
    return out


d = load_hanna()
F = np.load("data/features/hanna_L12_16k.npz")
pos = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"])
tr = d[d.split == "train"].reset_index(drop=True)
row = pos.loc[tr["Story ID"]].to_numpy()
human = tr.is_human.to_numpy()
eng, logw = tr.Engagement.to_numpy(), tr.log_words.to_numpy()

# Engagement with the part explained by source and length removed (fitted on the same training rows).
Z = np.column_stack([pd.get_dummies(tr.Model).to_numpy(float), logw])
eng_resid = eng - Z @ np.linalg.lstsq(Z, eng, rcond=None)[0]

feats = pd.read_csv("results/hanna_engagement_features.csv").head(TOP_N)
records = []
for rank, f in enumerate(feats.itertuples(index=False), 1):
    fid, pooling = int(f.feature), f.pooling
    raw = F[pooling][row, fid]
    x = np.log1p(raw)                         # what the probe sees
    order = np.argsort(-raw)
    rho = lambda a, b: round(float(spearmanr(a, b)[0]), 2)
    stats = dict(
        fires_in=round(float((F["max"][row, fid] > 0).mean()), 3),
        rho_engagement=rho(x, eng), rho_engagement_system=rho(x[~human], eng[~human]),
        rho_engagement_resid=rho(x, eng_resid), rho_log_words=rho(x, logw),
        human_minus_system_sd=round(float((x[human].mean() - x[~human].mean()) / (x.std() or 1)), 2),
        top20_sources=tr.Model.iloc[order[:20]].value_counts().to_dict())
    stories = []
    for i in order[:N_STORIES]:
        sid, text = int(tr["Story ID"].iloc[i]), tr.Story.iloc[i]
        tokens, values, approx = token_values(fid, sid, text)
        stored = dict(max=float(F["max"][row[i], fid]), mean=float(F["mean"][row[i], fid]))
        stories.append(dict(
            story_id=sid, source=tr.Model.iloc[i], engagement=round(float(eng[i]), 2), words=int(tr.words.iloc[i]),
            prompt=tr.Prompt.iloc[i][:160], stored_max=round(stored["max"], 2), rebuilt_max=round(float(values.max()), 2),
            stored_mean=round(stored["mean"], 4), rebuilt_mean=round(float(values.mean()), 4),
            share_of_tokens=round(float((values > 0).mean()), 3), n_tokens_rebuilt=len(tokens),
            n_tokens_stored=int(F["n_tokens"][row[i]]), windows_approx=bool(approx.any()), spots=spots(tokens, values)))
    records.append(dict(rank=rank, feature=fid, pooling=pooling, weight=round(float(f.weight), 4),
                        url=f.neuronpedia, neuronpedia=describe(fid), stats=stats, stories=stories))
    print(rank, fid, pooling, "done", flush=True)

json.dump(records, open(f"{OUT}/evidence.json", "w"), indent=1)

# Plain-text version for reading.
with open(f"{OUT}/evidence.txt", "w") as fh:
    for r in records:
        s, n = r["stats"], r["neuronpedia"]
        fh.write(f"\n=== #{r['rank']} feature {r['feature']} ({r['pooling']}) weight {r['weight']:+.4f}\n")
        fh.write(f"Neuronpedia: {n['description']} | fires on {n['frac_nonzero']} of general tokens | promotes {n['promotes']}\n")
        for e in n["examples"][:3]:
            fh.write(f"   NP {e['value']}: {e['text']}\n")
        fh.write(f"HANNA train: fires in {s['fires_in']:.0%} of stories | rho Engagement {s['rho_engagement']} (system {s['rho_engagement_system']}, "
                 f"after removing source+length {s['rho_engagement_resid']}) | rho length {s['rho_log_words']} | human-system {s['human_minus_system_sd']} SD\n")
        fh.write(f"   top-20 stories by source: {s['top20_sources']}\n")
        for st in r["stories"]:
            fh.write(f" story {st['story_id']} [{st['source']}, Eng {st['engagement']}, {st['words']} w] max {st['rebuilt_max']} (stored {st['stored_max']}) "
                     f"mean {st['rebuilt_mean']} (stored {st['stored_mean']}) fires on {st['share_of_tokens']:.0%} of tokens\n")
            for sp in st["spots"]:
                fh.write(f"     {sp['value']}: {sp['text']}\n")
print("wrote", f"{OUT}/evidence.json", "and evidence.txt")
