"""Plot or prose? A blind test with outside judges.

Planned on 4 December 2026, after the judges' full-text answers (src/litbench_claims.py) had been read. In those answers a
judge saw the whole story while it judged the plot, so a "better plot" could be an echo of better prose. Here each judge
sees only one side of a story:

  plot arm    only a plain outline of what happens in each story, written by a model that is not a judge, in one
              uniform manner for all stories. Nothing of the story's own wording is left.
  prose arm   only a random sample of each story's sentences, in random order, the same number of words for both
              stories. The plot cannot be followed.

    PYTHONPATH=src .venv/bin/python -I src/litbench_blind.py build                         # no model call, nothing spent
    PYTHONPATH=src .venv/bin/python -I src/litbench_blind.py outline --model deepseek-v3.2 # one call per story
    PYTHONPATH=src .venv/bin/python -I src/litbench_blind.py judge --arm plot  --model kimi-k2.5
    PYTHONPATH=src .venv/bin/python -I src/litbench_blind.py judge --arm prose --model kimi-k2.5
    PYTHONPATH=src .venv/bin/python -I src/litbench_blind.py judge --arm plot --model kimi-k2.5 --swap --limit 200   # position check
    PYTHONPATH=src .venv/bin/python -I src/litbench_blind_analysis.py

The pairs are the 1,000 held-out pairs of results/litbench_claims/pairs.jsonl, shown as A and B in the same order as before.
Files, all in results/litbench_blind/: samples.jsonl, outlines_<model>.jsonl, answers_<arm>_<judge>.jsonl.
The key for the model calls is read from .env by the code of litbench_judge_run.py and is never printed.
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from litbench_claims import converse
from litbench_judge_run import JUDGES, load_env, make_converse_client
from litbench_tokens import NOTE          # a note to readers: an "Edit:" line, thanks for reading, links, requests for feedback

RES = os.environ.get("CS230_RESULTS", "results")
PAIRS = f"{RES}/litbench_claims/pairs.jsonl"
OUT = os.environ.get("CS230_BLIND_DIR", f"{RES}/litbench_blind")      # another folder for dry runs
SAMPLE_WORDS = 200        # words of sentences shown from each story (less if a story is shorter)
MIN_WORDS = 3             # a sentence needs at least this many words to be sampled
N_EVENTS = 6              # every outline has exactly this many events, so its length says little about the story

SENT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’\)\*]))\s+")

OUTLINE_SYSTEM = ("You help with a research study of fiction writing. You turn a short story into a plain outline of what happens in it. "
                  "The stories come from an online forum for short fiction; some are rough, and some contain mature themes. You answer in JSON.")
OUTLINE_USER = """Below is a short story that someone wrote in answer to a writing prompt on an online fiction forum.

<writing_prompt>
{prompt}
</writing_prompt>

<story>
{story}
</story>

Write a plain outline of what happens in this story, for a person who has not read it. The outline must give the plot and nothing about how the story is written.

Rules:
- "events": exactly {n} items. Together they cover the whole story, from its start to just before its end, in the order in which the story tells things. Each item is one plain sentence in the present tense of 12 to 25 words.
- "ending": one plain sentence of 12 to 25 words that says how the story ends.
- Say only what happens: who does what, what is revealed, what changes. Put a twist or a reveal at the place where the story gives it.
- Keep the links that the story itself makes between events (why someone acts, what an event leads to). Do not invent a link, a motive or an event that the story does not give.
- Use plain, neutral words of your own. Do not quote the story, do not reuse its phrases and do not imitate its voice.
- Do not judge the story or its writing in any way. No words like "beautifully", "clumsily", "confusing", "vivid" or "predictable". Do not mention spelling, grammar, style, layout or length.
- Write correct, simple English, however the story is written. If a part is hard to follow, state plainly what a careful reader can tell happens.
- Leave out everything that is not the story itself: notes by the author, edits, thanks to readers, links, pointers to the author's other writing. The outline never mentions the story's own author, its readers or the place where it was posted. The "ending" is the last thing that happens inside the story.

Reply with one JSON object and nothing else, with exactly the keys "events" (a list of {n} strings) and "ending" (a string)."""
OUTLINE_SCHEMA = {"type": "object", "properties": {"events": {"type": "array", "items": {"type": "string"}}, "ending": {"type": "string"}},
                  "required": ["events", "ending"], "additionalProperties": False}

JUDGE_SYSTEM = ("You are a careful reader helping with a research study of fiction writing. You compare two short stories, called A and B, "
                "from a limited view of each. Judge only what is in front of you. The stories come from an online forum for short fiction; "
                "some are rough, and some contain mature themes.")
BETTER = 'which story would more readers of an online fiction forum prefer and upvote? A or B. You must choose one.'
ITEMS = json.load(open(f"{RES}/litbench_claims/items.json"))
PLOT_ITEMS = [(x["id"], x["property"]) for x in ITEMS if x["kind"] == "plot"]                  # the eight plot properties, worded as on the full text
LANGUAGE = next(x["property"] for x in ITEMS if x["kind"] == "style" and "language" in x["property"])
ABS = ["A", "B", "same"]
ARMS = {
    "plot": dict(
        user="""Two authors each wrote a short story in answer to the same writing prompt on an online fiction forum. You do not see the stories. You see a plain outline of each: what happens in it, in order. One outside person wrote both outlines afterwards, in the same plain manner and with the same number of lines. The wording of an outline therefore tells you nothing about how well a story is written; it tells you only what happens.

<writing_prompt>
{prompt}
</writing_prompt>

<outline_A>
{a}
</outline_A>

<outline_B>
{b}
</outline_B>

Below is a list of properties that a story can have more or less of. For each property, say which story has MORE of it: "A", "B", or "same" if there is no real difference or neither story has it. Judge each property on its own.

""" + "\n".join(f"{i}: {t}" for i, t in PLOT_ITEMS) + """

Then answer one more question:
better: """ + BETTER + """

Reply with one JSON object and nothing else, with exactly these keys in this order: """ + ", ".join(f'"{i}"' for i, _ in PLOT_ITEMS) + """ (each "A", "B" or "same"), "better" ("A" or "B").""",
        keys={**{i: ABS for i, _ in PLOT_ITEMS}, "better": ["A", "B"]}),
    "prose": dict(
        user="""Two authors each wrote a short story in answer to the same writing prompt on an online fiction forum. You do not see the stories. From each story you see a random sample of its sentences, in random order, about the same number of words for both. The plot cannot be followed from these samples. Judge only how the sentences are written.

<sentences_from_A>
{a}
</sentences_from_A>

<sentences_from_B>
{b}
</sentences_from_B>

For each of the two properties below, say which story has MORE of it: "A", "B", or "same" if there is no real difference.

language: """ + LANGUAGE + """
writing: good writing at the level of the sentence (voice, rhythm, concrete detail)

Then answer one more question:
better: """ + BETTER + """

Reply with one JSON object and nothing else, with exactly these keys in this order: "language", "writing" (each "A", "B" or "same"), "better" ("A" or "B").""",
        keys={"language": ABS, "writing": ABS, "better": ["A", "B"]}),
}


def pairs():
    return [json.loads(l) for l in open(PAIRS)]


def keys_of(p):
    return (p["winner_key"], p["loser_key"]) if p["a_is"] == "winner" else (p["loser_key"], p["winner_key"])


def sentences(text):
    """Whole sentences of a story, without notes to readers. Returns (kept, number of note sentences left out)."""
    out, notes = [], 0
    for line in text.splitlines():
        for s in SENT.split(" ".join(line.split())):
            if len(s.split()) < MIN_WORDS:
                continue
            if NOTE.search(s):
                notes += 1
                continue
            out.append(s)
    return out, notes


def sample(sents, key, target):
    order = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:12], 16)).permutation(len(sents))
    got, n = [], 0
    for i in order:
        if n >= target:
            break
        got.append(sents[i])
        n += len(sents[i].split())
    return got, n


def build(args):
    os.makedirs(OUT, exist_ok=True)
    P = pairs()
    rows = []
    for p in P:
        ka, kb = keys_of(p)
        (sa, na), (sb, nb) = sentences(p["a"]), sentences(p["b"])
        target = min(SAMPLE_WORDS, sum(len(s.split()) for s in sa), sum(len(s.split()) for s in sb))
        (ga, wa), (gb, wb) = sample(sa, ka, target), sample(sb, kb, target)
        rows.append({"id": p["id"], "a_is": p["a_is"], "target": target, "a_words": wa, "b_words": wb, "a_notes_left_out": na, "b_notes_left_out": nb,
                     "a_sentences": len(sa), "b_sentences": len(sb), "a_story_words": len(p["a"].split()), "b_story_words": len(p["b"].split()), "a": ga, "b": gb})
    with open(f"{OUT}/samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    w = np.array([[r["a_words"], r["b_words"]] for r in rows], float)
    print(f"{len(rows)} pairs | words in a sample: median {np.median(w):.0f}, 5th to 95th percentile {np.percentile(w, 5):.0f} to {np.percentile(w, 95):.0f} | "
          f"pairs with a target under {SAMPLE_WORDS}: {sum(r['target'] < SAMPLE_WORDS for r in rows)} | "
          f"median difference in words inside a pair: {np.median(np.abs(w[:, 0] - w[:, 1])):.0f} | "
          f"stories with a note left out: {sum((r['a_notes_left_out'] > 0) + (r['b_notes_left_out'] > 0) for r in rows)} | "
          f"share of a story's words that is shown: median {np.median([r[x + '_words'] / r[x + '_story_words'] for r in rows for x in 'ab']):.0%}")
    print(f"wrote {OUT}/samples.jsonl")


def run(todo, work, path, prices, args, what):
    """Ask every item of todo with work(), append the results to path, stop at the cost limit."""
    p_in, p_out = prices
    lock, t0, tot = threading.Lock(), time.time(), {"in": 0, "out": 0, "ok": 0, "bad": 0, "stop": False}
    cost = lambda: (tot["in"] * p_in + tot["out"] * p_out) / 1e6

    def guarded(x):
        return None if tot["stop"] else work(x)

    with open(path, "a") as fh, ThreadPoolExecutor(args.workers) as pool:
        for i, fut in enumerate(as_completed([pool.submit(guarded, x) for x in todo])):
            r = fut.result()
            if r is None:
                continue
            with lock:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
                tot["in"] += r.get("input_tokens", 0); tot["out"] += r.get("output_tokens", 0)
                tot["ok" if "error" not in r else "bad"] += 1
                if "error" in r and tot["bad"] <= 5:
                    print(f"   problem: {r['error']} | {r.get('detail')}")
                if tot["ok"] == 0 and tot["bad"] >= 8 and not tot["stop"]:
                    tot["stop"] = True
                    print("   the first 8 requests all failed: stopping.")
                if not args.dry_run and cost() >= args.max_cost and not tot["stop"]:
                    tot["stop"] = True
                    print(f"   reached the limit of ${args.max_cost:.2f}: stopping")
                if (i + 1) % 200 == 0:
                    print(f"   {i + 1} of {len(todo)} | ${cost():.2f} so far | {time.time() - t0:.0f}s", flush=True)
    print(f"{what}: answered {tot['ok']}, problems {tot['bad']} | tokens in {tot['in']:,}, out {tot['out']:,} | cost at the listed prices ${cost():.2f} | {time.time() - t0:.0f}s"
          + (" [dry run: made-up answers, nothing spent]" if args.dry_run else ""), flush=True)


def clean(s):
    return " ".join(str(s).split())


def outline(args):
    os.makedirs(OUT, exist_ok=True)
    stories = {}
    for p in pairs():
        ka, kb = keys_of(p)
        stories.setdefault(ka, (p["prompt"], p["a"]))
        stories.setdefault(kb, (p["prompt"], p["b"]))
    path = f"{OUT}/outlines_{'dryrun' if args.dry_run else args.model}.jsonl"
    done = {r["key"] for r in map(json.loads, open(path)) if "error" not in r} if os.path.exists(path) else set()
    todo = [k for k in stories if k not in done]
    if args.limit:
        todo = todo[:args.limit]
    model_id, p_in, p_out, lab = JUDGES[args.model][:4]
    print(f"{len(stories)} stories, {len(done)} outlined before, {len(todo)} to do now | writer {args.model} ({lab})" + (" | DRY RUN" if args.dry_run else ""))
    if not todo:
        return
    client, state = (None, {}) if args.dry_run else (make_converse_client(args), {})

    def work(k):
        prompt, story = stories[k]
        if args.dry_run:
            r = {"input_tokens": len(story) // 4, "output_tokens": 200, "answer": {"events": [f"Event {i + 1} of story {k[:6]} happens here in plain words." for i in range(N_EVENTS)], "ending": "The story ends."}}
        else:
            r = converse(client, model_id, OUTLINE_SYSTEM, OUTLINE_USER.format(prompt=prompt.strip(), story=story.strip(), n=N_EVENTS), OUTLINE_SCHEMA, args.max_tokens, state)
        out = {"key": k, "writer": args.model, **{x: v for x, v in r.items() if x != "answer"}}
        a = r.get("answer")
        if a is not None:
            ev = [clean(e) for e in a.get("events", [])] if isinstance(a.get("events"), list) else []
            end = clean(a.get("ending", ""))
            if len(ev) == N_EVENTS and all(ev) and end:
                out.update(events=ev, ending=end)
            else:
                out.update(error="wrong_shape", detail=f"{len(ev)} events, ending {'present' if end else 'missing'}")
        return out

    run(todo, work, path, (p_in, p_out), args, "outlines")


def render_outline(o):
    return "\n".join(f"{i + 1}. {e}" for i, e in enumerate(o["events"])) + f"\nEnding: {o['ending']}"


def judge(args):
    arm = ARMS[args.arm]
    P = pairs()
    if args.arm == "plot":
        path_o = f"{OUT}/outlines_{'dryrun' if args.dry_run else args.writer}.jsonl"
        O = {r["key"]: r for r in map(json.loads, open(path_o)) if "error" not in r}
        view = {p["id"]: tuple(render_outline(O[k]) for k in keys_of(p)) for p in P if all(k in O for k in keys_of(p))}
    else:
        S = {r["id"]: r for r in map(json.loads, open(f"{OUT}/samples.jsonl"))}
        view = {i: tuple("\n".join("- " + s for s in r[x]) for x in ("a", "b")) for i, r in S.items()}
    if args.swap:                                   # position check: the same views with A and B exchanged
        view = {i: (b, a) for i, (a, b) in view.items()}
    path = f"{OUT}/answers_{args.arm}{'_swapped' if args.swap else ''}_{'dryrun' if args.dry_run else args.model}.jsonl"
    done = {r["id"] for r in map(json.loads, open(path)) if "error" not in r} if os.path.exists(path) else set()
    todo = [p for p in P if p["id"] in view and p["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    model_id, p_in, p_out, lab = JUDGES[args.model][:4]
    stamp = hashlib.md5(arm["user"].encode()).hexdigest()[:12]
    print(f"arm {args.arm}: {len(P)} pairs, {len(view)} with a view, {len(done)} answered before, {len(todo)} to ask now | judge {args.model} ({lab}) | prompt {stamp}" + (" | DRY RUN" if args.dry_run else ""))
    if not todo:
        return
    schema = {"type": "object", "properties": {k: {"type": "string", "enum": v} for k, v in arm["keys"].items()}, "required": list(arm["keys"]), "additionalProperties": False}
    client, state = (None, {}) if args.dry_run else (make_converse_client(args), {})

    def work(p):
        a, b = view[p["id"]]
        if args.dry_run:
            h = int(hashlib.md5((p["id"] + args.arm + args.model + str(args.swap)).encode()).hexdigest(), 16)
            r = {"input_tokens": (len(a) + len(b)) // 4 + 300, "output_tokens": 20, "answer": {k: v[(h >> (3 * j)) % len(v)] for j, (k, v) in enumerate(arm["keys"].items())}}
        else:
            r = converse(client, model_id, JUDGE_SYSTEM, arm["user"].format(prompt=p["prompt"].strip(), a=a, b=b), schema, args.max_tokens, state)
        a_is = p["a_is"] if not args.swap else ("loser" if p["a_is"] == "winner" else "winner")
        out = {"id": p["id"], "a_is": a_is, "swapped": bool(args.swap), "judge": args.model, "arm": args.arm, "prompt_version": stamp, **{k: v for k, v in r.items() if k != "answer"}}
        ans = r.get("answer")
        if ans is not None:
            got = {k: next((x for x in v if x.lower() == str(ans.get(k, "")).strip().lower()), None) for k, v in arm["keys"].items()}
            if all(got.values()):
                out.update(got)
            else:
                out.update(error="incomplete_answer", detail=str(ans)[:120])
        return out

    run(todo, work, path, (p_in, p_out), args, f"arm {args.arm}, judge {args.model}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "outline", "judge"])
    ap.add_argument("--arm", choices=list(ARMS), default="plot")
    ap.add_argument("--model", default="kimi-k2.5")
    ap.add_argument("--writer", default="deepseek-v3.2", help="the model whose outlines the plot arm shows")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-2"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--max-cost", type=float, default=4.0)
    ap.add_argument("--swap", action="store_true", help="show A and B exchanged (use with --limit for a position check)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    got = load_env()
    if "AWS_REGION" in got:
        args.region = os.environ["AWS_REGION"]
    assert args.model in JUDGES, f"unknown model {args.model}"
    {"build": build, "outline": outline, "judge": judge}[args.step](args)
