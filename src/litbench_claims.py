"""From features to tested claims: name the probe's strongest SAE features, then check each name on held-out story pairs.

    PYTHONPATH=src .venv/bin/python src/litbench_claims.py build                      # no model call, nothing spent
    PYTHONPATH=src .venv/bin/python src/litbench_claims.py name  --model glm-5        # 40 short calls (a few cents)
    PYTHONPATH=src .venv/bin/python src/litbench_claims.py judge --model kimi-k2.5    # one call per held-out pair
    PYTHONPATH=src .venv/bin/python src/litbench_claims_analysis.py

The method follows the "name a feature, then test the name" line of work (HypotheSAEs; What's In My Human Feedback).

build   Takes the 20 SAE features with the largest positive and the 20 with the largest negative weight in the story probe
        (results/litbench_probe/weights_sae_mean.npz). The evidence for a name is what an earlier script saved
        (results/litbench_features/spots.json): for each feature, twelve passages from TRAINING stories with the token
        where the feature is strongest marked. Picks 1,000 TEST pairs, one per prompt: the 500 that the outside judges
        read before, and 500 more.
name    A language model sees one feature's passages and writes (a) what the marked tokens have in common and (b) a
        property of a whole story that a reader could compare between two stories. It never sees a weight, a vote or a
        test story. The names are then frozen in items.json together with ten properties written by hand: eight about
        plot (cause and effect, a turn, set-up and pay-off, an ending that resolves, ...) and two about style that the
        judges answered before (clean language, dialogue), as a check. The order of the list is shuffled once.
judge   A language model reads the two stories of a held-out pair, as A and B in an order fixed by a hash, and says for
        every property which story has more of it: A, B or same. It is not told which story won, where a property
        comes from, or anything about features.

Files, all in results/litbench_claims/: features.json, pairs.jsonl, names.json, items.json, answers_<judge>.jsonl.
The key for the model calls is read from .env by the code of litbench_judge_run.py and is never printed.
"""
import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from litbench_judge_run import JUDGES, load_env, make_converse_client

DATA, RES = os.environ.get("CS230_DATA", "data"), os.environ.get("CS230_RESULTS", "results")
OUT = f"{RES}/litbench_claims"
N_EACH, N_PAIRS, SEED = 20, 1000, 230

BY_HAND = [  # (kind, property): "this story has more ..."
    ("plot", "events that follow from one another as cause and effect"),
    ("plot", "a clear turning point or twist that changes the direction of the story"),
    ("plot", "set-up early in the story that pays off later"),
    ("plot", "an ending that resolves what the story set up"),
    ("plot", "tension that builds towards a high point"),
    ("plot", "a main character who changes or learns something by the end"),
    ("plot", "a complete arc with a beginning, a middle and an end"),
    ("plot", "an original, unexpected take on the writing prompt"),
    ("style", "correct, clean language (grammar, spelling, word choice)"),
    ("style", "spoken dialogue"),
]

NAME_SYSTEM = "You help label internal features of a language model for a research study of fiction writing. You answer in JSON."
NAME_USER = """A language model read many short stories from an online fiction forum. Below are {n} passages from those stories. In each passage one token is marked [[like this]]: one internal feature of the model was most active at that token. ("⏎" is a line break.)

{passages}

Tokens the feature most often sits on: {tokens}

Do two things.
1. Say what the marked tokens, in their context, have in common.
2. Turn that into a property of a whole story that a careful reader could compare between two stories.

Reply with one JSON object with exactly these keys:
- "label": at most 12 words, what the feature reacts to.
- "property": a noun phrase of at most 16 words that completes the sentence "Compared with the other story, this story has more ...". It must be concrete and checkable from the text, and must not contain a judgement such as good, bad, better or weak.
- "level": "word", "sentence" or "story": the smallest stretch of text a reader must see to notice the property.
- "clear": true or false. false if the passages share nothing that you can name."""
NAME_SCHEMA = {"type": "object", "properties": {"label": {"type": "string"}, "property": {"type": "string"}, "level": {"type": "string", "enum": ["word", "sentence", "story"]},
                                                "clear": {"type": "boolean"}}, "required": ["label", "property", "level", "clear"], "additionalProperties": False}

JUDGE_SYSTEM = ("You are a careful reader helping with a research study of fiction writing. You compare two short stories, called A and B, "
                "on a fixed list of properties. Judge only the text in front of you. The stories come from an online forum for short "
                "fiction; some are rough, and some contain mature themes.")
JUDGE_USER = """Below are two short stories, A and B, written by different authors in answer to the same writing prompt on an online fiction forum.

<writing_prompt>
{prompt}
</writing_prompt>

<story_A>
{a}
</story_A>

<story_B>
{b}
</story_B>

Below is a list of properties that a story can have more or less of. For each property, say which story has MORE of it: "A", "B", or "same" if there is no real difference or neither story has it.

Judge each property on its own, from the text alone. Do not let your overall liking of a story decide: a story you like less can have more of a property. Some properties are small matters of wording or layout; others are about the story as a whole.

{items}

Reply with one JSON object and nothing else, with exactly the keys {first} to {last} in this order, each with the value "A", "B" or "same"."""


def first_is_a(*parts):                  # as in litbench_judge_pairs.py, so the 500 earlier pairs keep their order
    return int(hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest(), 16) % 2 == 0


def build(args):
    os.makedirs(OUT, exist_ok=True)
    z = np.load(f"{RES}/litbench_probe/weights_sae_mean.npz")
    keep, w = z["keep"], z["w"]
    order = np.argsort(-w)
    chosen = [(int(keep[j]), float(w[j])) for j in list(order[:N_EACH]) + list(order[::-1][:N_EACH])]
    spots = json.load(open(f"{RES}/litbench_features/spots.json"))
    words = pd.read_csv(f"{RES}/litbench_features/words.csv")
    desc = json.load(open(f"{RES}/litbench_probe/descriptions.json"))
    feats = []
    for f, wt in chosen:
        assert str(f) in spots, f"no saved passages for feature {f}"
        passages = [s["text"] for story in spots[str(f)] for s in story["spots"]]
        toks = words[words.feature == f].sort_values("rank").token.astype(str).head(10).tolist()
        feats.append({"feature": f, "weight": wt, "passages": passages, "tokens": toks, "neuronpedia": " ".join(desc.get(str(f), {}).get("description", "").split())})
    json.dump(feats, open(f"{OUT}/features.json", "w"), indent=1, ensure_ascii=False)
    print(f"features: {len(feats)} ({N_EACH} with the largest positive weight, {N_EACH} with the largest negative) | passages per feature: "
          f"{min(len(x['passages']) for x in feats)} to {max(len(x['passages']) for x in feats)}, all from training stories")

    pk = pd.read_csv(f"{DATA}/features/litbench_L12_16k_slices/pairs_keys.csv")
    te = pk[pk.split == "test"]
    old = [int(json.loads(l)["key"]) for l in open(f"{RES}/litbench_judge/comparisons.jsonl") if '"set": "votes"' in l]
    first = te[te.row.isin(old)]
    rest = te[~te.group.isin(first.group)].drop_duplicates("group").sample(frac=1, random_state=SEED).head(N_PAIRS - len(first))
    val = pd.concat([first, rest])
    assert val.group.is_unique and len(val) == N_PAIRS
    raw = pd.read_parquet(f"{DATA}/litbench/train.parquet", columns=["prompt", "chosen_story", "rejected_story"])
    with open(f"{OUT}/pairs.jsonl", "w") as fh:
        for r in val.itertuples():
            win, lose = raw.chosen_story.iloc[r.row], raw.rejected_story.iloc[r.row]
            a_first = first_is_a("votes", r.row)
            fh.write(json.dumps({"id": f"votes|{r.row}", "row": int(r.row), "group": int(r.group), "winner_key": r.chosen_key, "loser_key": r.rejected_key,
                                 "judged_before": bool(r.row in set(old)), "a_is": "winner" if a_first else "loser", "prompt": str(raw.prompt.iloc[r.row]),
                                 "a": win if a_first else lose, "b": lose if a_first else win}, ensure_ascii=False) + "\n")
    print(f"pairs: {len(val)} test pairs, one per prompt ({len(first)} read by the judges before, {len(rest)} new) -> {OUT}/pairs.jsonl")


def read_json(text):
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except ValueError:
        return None


def converse(client, model_id, system, user, schema, max_tokens, state):
    """One request. state["level"]: 1 = send the answer format, 2 = the prompt alone asks for JSON (after a refusal of the format)."""
    from botocore.exceptions import BotoCoreError, ClientError
    fmt = {"textFormat": {"type": "json_schema", "structure": {"jsonSchema": {"schema": json.dumps(schema), "name": "answer"}}}}
    kw = dict(modelId=model_id, system=[{"text": system}], inferenceConfig={"maxTokens": max_tokens}, messages=[{"role": "user", "content": [{"text": user}]}])
    while True:
        level = state.get("level", 1)
        kw.pop("outputConfig", None)
        if level < 2:
            kw["outputConfig"] = fmt
        try:
            r = client.converse(**kw)
            break
        except ClientError as e:
            code, msg = e.response.get("Error", {}).get("Code", "ClientError"), str(e)[:300]
            if code == "ValidationException" and level < 2:
                state["level"] = 2
                state.setdefault("dropped", []).append(msg)
                continue
            return {"error": code, "detail": msg}
        except BotoCoreError as e:
            return {"error": "connection", "detail": str(e)[:200]}
    u = r.get("usage", {})
    out = {"input_tokens": u.get("inputTokens", 0), "output_tokens": u.get("outputTokens", 0), "stop_reason": r.get("stopReason")}
    if r.get("stopReason") in ("content_filtered", "guardrail_intervened"):
        return {**out, "error": "refusal", "detail": r.get("stopReason")}
    text = "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b)
    ans = read_json(text)
    return {**out, "answer": ans} if isinstance(ans, dict) else {**out, "error": "unreadable_answer", "detail": text[:200]}


def name(args):
    path = f"{OUT}/names.json"
    assert not os.path.exists(f"{OUT}/items.json") or args.force, "items.json exists: the names are frozen. Use --force only before any judge has run."
    feats = json.load(open(f"{OUT}/features.json"))
    names = json.load(open(path)) if os.path.exists(path) and not args.force else {}
    model_id, p_in, p_out = JUDGES[args.model][:3]
    client, state, tot = make_converse_client(args), {}, [0, 0]

    def one(x):
        user = NAME_USER.format(n=len(x["passages"]), passages="\n".join(f"{i + 1}. {p}" for i, p in enumerate(x["passages"])), tokens=", ".join(repr(t) for t in x["tokens"]) or "(not recorded)")
        for _ in range(3):
            r = converse(client, model_id, NAME_SYSTEM, user, NAME_SCHEMA, 1500, state)
            a = r.get("answer")
            if a and isinstance(a.get("property"), str) and a.get("level") in ("word", "sentence", "story"):
                return x["feature"], {"label": " ".join(str(a.get("label", "")).split()), "property": " ".join(a["property"].split()).rstrip("."), "level": a["level"],
                                      "clear": bool(a.get("clear", True)), "named_by": args.model}, r
        return x["feature"], None, r

    todo = [x for x in feats if str(x["feature"]) not in names]
    with ThreadPoolExecutor(args.workers) as pool:
        for f, got, r in pool.map(one, todo):
            tot[0] += r.get("input_tokens", 0); tot[1] += r.get("output_tokens", 0)
            if got:
                names[str(f)] = got
            else:
                print(f"   no name for feature {f}: {r.get('error')} | {r.get('detail')}")
    json.dump(names, open(path, "w"), indent=1, ensure_ascii=False)
    print(f"named {len(names)} of {len(feats)} features with {args.model} | cost about ${(tot[0] * p_in + tot[1] * p_out) / 1e6:.2f}")
    if len(names) < len(feats):
        print("some features have no name yet: run the same command again")
        return
    items = [{"kind": "feature", "feature": x["feature"], "weight": x["weight"], "property": names[str(x["feature"])]["property"], "label": names[str(x["feature"])]["label"],
              "level": names[str(x["feature"])]["level"], "clear": names[str(x["feature"])]["clear"]} for x in feats]
    items += [{"kind": k, "feature": None, "weight": None, "property": p, "label": "(written by hand)", "level": "story" if k == "plot" else "word", "clear": True} for k, p in BY_HAND]
    order = np.random.default_rng(SEED).permutation(len(items))
    items = [{"id": f"p{i + 1:02d}", **items[j]} for i, j in enumerate(order)]
    json.dump(items, open(f"{OUT}/items.json", "w"), indent=1, ensure_ascii=False)
    print(f"froze {len(items)} properties in {OUT}/items.json ({sum(x['kind'] == 'feature' for x in items)} from features, {len(BY_HAND)} written by hand)")
    for x in sorted(items, key=lambda x: (x["kind"], -(x["weight"] or 0))):
        print(f"   {x['id']} {x['kind']:8s}" + (f" {x['feature']:6d} w {x['weight']:+.4f} [{x['level']:8s}]{'' if x['clear'] else ' UNCLEAR'}" if x["kind"] == "feature" else " " * 30) + f" more {x['property']}")


def judge(args):
    items = json.load(open(f"{OUT}/items.json"))
    ids = [x["id"] for x in items]
    listing = "\n".join(f"{x['id']}: {x['property']}" for x in items)
    schema = {"type": "object", "properties": {i: {"type": "string", "enum": ["A", "B", "same"]} for i in ids}, "required": ids, "additionalProperties": False}
    stamp = hashlib.md5(listing.encode()).hexdigest()[:12]
    P = [json.loads(l) for l in open(f"{OUT}/pairs.jsonl")]
    path = f"{OUT}/answers_{'dryrun' if args.dry_run else args.model}.jsonl"
    done = {r["id"] for r in map(json.loads, open(path)) if "error" not in r} if os.path.exists(path) else set()
    todo = [p for p in P if p["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    model_id, p_in, p_out, lab = JUDGES[args.model][:4]
    print(f"{len(P)} pairs, {len(done)} answered before, {len(todo)} to ask now | judge {args.model} ({lab}) | {len(ids)} properties, list {stamp}" + (" | DRY RUN" if args.dry_run else ""))
    if not todo:
        return
    client, state = (None, {}) if args.dry_run else (make_converse_client(args), {})
    norm = {"a": "A", "b": "B", "same": "same"}

    def work(p):
        if tot["stop"]:
            return None
        if args.dry_run:
            h = int(hashlib.md5(p["id"].encode()).hexdigest(), 16)
            r = {"input_tokens": (len(p["a"]) + len(p["b"]) + len(listing)) // 4, "output_tokens": 8 * len(ids), "answer": {i: ["A", "B", "same"][(h >> (2 * k)) % 3] for k, i in enumerate(ids)}}
        else:
            r = converse(client, model_id, JUDGE_SYSTEM, JUDGE_USER.format(prompt=p["prompt"].strip(), a=p["a"].strip(), b=p["b"].strip(), items=listing, first=ids[0], last=ids[-1]),
                         schema, args.max_tokens, state)
        out = {"id": p["id"], "a_is": p["a_is"], "judge": args.model, "list": stamp, **{k: v for k, v in r.items() if k != "answer"}}
        a = r.get("answer")
        if a is not None:
            got = {i: norm.get(str(a.get(i, "")).strip().lower()) for i in ids}
            if all(got.values()):
                out.update(got)
            else:
                out.update(error="incomplete_answer", detail=f"{sum(v is None for v in got.values())} of {len(ids)} properties missing or unreadable")
        return out

    lock, t0, tot = threading.Lock(), time.time(), {"in": 0, "out": 0, "ok": 0, "bad": 0, "stop": False}
    cost = lambda: (tot["in"] * p_in + tot["out"] * p_out) / 1e6
    with open(path, "a") as fh, ThreadPoolExecutor(args.workers) as pool:
        for i, fut in enumerate(as_completed([pool.submit(work, p) for p in todo])):
            r = fut.result()
            if r is None:
                continue
            with lock:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
                tot["in"] += r.get("input_tokens", 0); tot["out"] += r.get("output_tokens", 0)
                tot["ok" if "error" not in r else "bad"] += 1
                if "error" in r and tot["bad"] <= 5:
                    print(f"   problem with {r['id']}: {r['error']} | {r.get('detail')}")
                if tot["ok"] == 0 and tot["bad"] >= 8 and not tot["stop"]:
                    tot["stop"] = True
                    print("   the first 8 requests all failed: stopping.")
                if not args.dry_run and cost() >= args.max_cost and not tot["stop"]:
                    tot["stop"] = True
                    print(f"   reached the limit of ${args.max_cost:.0f}: stopping")
                if (i + 1) % 100 == 0:
                    print(f"   {i + 1} of {len(todo)} | ${cost():.2f} so far | {time.time() - t0:.0f}s", flush=True)
    if state.get("dropped"):
        print(f"note: the model did not take the fixed answer format ({state['dropped'][0][:120]}); the run went on with the prompt alone.")
    print(f"answered {tot['ok']}, problems {tot['bad']} | tokens in {tot['in']:,}, out {tot['out']:,} | cost at the listed prices ${cost():.2f} | {time.time() - t0:.0f}s"
          + (" [dry run: made-up answers, nothing spent]" if args.dry_run else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "name", "judge"])
    ap.add_argument("--model", default="kimi-k2.5")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-2"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--max-cost", type=float, default=6.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    got = load_env()
    if "AWS_REGION" in got:
        args.region = os.environ["AWS_REGION"]
    assert args.model in JUDGES, f"unknown model {args.model}"
    {"build": build, "name": name, "judge": judge}[args.step](args)
