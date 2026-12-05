"""Ask an outside judge (a hosted model on Amazon Bedrock) to compare the texts in results/litbench_judge/comparisons.jsonl.

THIS SCRIPT SPENDS MONEY when it is run without --dry-run. Run the small test first; it prints what the test cost and
an estimate for the rest. A hard limit (--max-cost, US dollars at the prices listed below) stops a run when reached.

    .venv/bin/python -I src/litbench_judge_pairs.py                    # once, free: builds the comparisons
    .venv/bin/python src/litbench_judge_run.py --list                  # free: the judges this script knows, with prices
    .venv/bin/python src/litbench_judge_run.py --dry-run --limit 50    # free: checks the plumbing with made-up answers

    # the real thing. The key comes from your terminal, or from a file .env in the project folder with the line
    # AWS_BEARER_TOKEN_BEDROCK=...  (the script reads it and never prints it):
    read -s AWS_BEARER_TOKEN_BEDROCK && export AWS_BEARER_TOKEN_BEDROCK   # paste your Bedrock API key, press Enter; it is not shown
    export AWS_REGION=us-east-2                # the region of your Bedrock console
    .venv/bin/python src/litbench_judge_run.py --check                                # which judges can this account use? (a fraction of a cent)
    .venv/bin/python src/litbench_judge_run.py --model deepseek-v3.2 --limit 30      # test: 30 comparisons, then the estimate
    .venv/bin/python src/litbench_judge_run.py --model deepseek-v3.2 --sets votes    # the 500 whole-story pairs only
    .venv/bin/python src/litbench_judge_run.py --model deepseek-v3.2                 # everything; a rerun skips what is answered

    # Claude on the Claude API instead of Bedrock:  export ANTHROPIC_API_KEY=...  and add  --platform anthropic

What a judge is asked: see CONT and WHOLE below. It sees two texts called A and B (the order is fixed by a hash when the
comparisons are built) and is never told which one is steered, which is the author's, or which won. It answers five
short questions in a fixed format, the overall preference last. Refusals and errors are written down and counted, not
retried with another model: a second model would mix two judges.

Every judge on Bedrock is called through Bedrock's Converse call (boto3), the call the Bedrock console's "Getting started"
page shows. With --platform anthropic, Claude is called through the Anthropic SDK instead. Answers go to
results/litbench_judge/answers_<judge>.jsonl.
"""
import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

RES = os.environ.get("CS230_RESULTS", "results")
OUT = f"{RES}/litbench_judge"

# name: Bedrock model ID for the Converse call, US dollars per million tokens (input, output), lab, note, whether an effort
# level is sent. IDs and prices were read on 3 December 2026 from the Bedrock model cards and price page. Claude prices
# are Anthropic's list prices: Bedrock bills Claude and GPT through AWS Marketplace and prints no per-token price on the cards.
JUDGES = {
    "claude-opus-4-6":   ("global.anthropic.claude-opus-4-6-v1", 5.00, 25.00, "Anthropic", "Marketplace billing; needs Anthropic's one-time use-case form in the Bedrock console", False),
    "claude-opus-4-7":   ("global.anthropic.claude-opus-4-7", 5.00, 25.00, "Anthropic", "Marketplace billing", True),
    "claude-opus-4-8":   ("global.anthropic.claude-opus-4-8", 5.00, 25.00, "Anthropic", "Marketplace billing", True),
    "claude-opus-5":     ("global.anthropic.claude-opus-5", 5.00, 25.00, "Anthropic", "Marketplace billing", True),
    "claude-opus-5-5":   ("global.anthropic.claude-opus-5-5", 4.00, 20.00, "Anthropic", "Marketplace billing", True),
    "claude-sonnet-4-6": ("global.anthropic.claude-sonnet-4-6", 3.00, 15.00, "Anthropic", "Marketplace billing; needs the same use-case form", False),
    "claude-sonnet-5-5": ("global.anthropic.claude-sonnet-5-5", 2.00, 10.00, "Anthropic", "Marketplace billing", True),
    "claude-haiku-5-5":  ("global.anthropic.claude-haiku-5-5", 0.10, 0.50, "Anthropic", "Marketplace billing", True),
    "gpt-5.5":           ("global.openai.gpt-5.5", 5.50, 33.00, "OpenAI", "Marketplace billing", False),
    "grok-4.7":          ("global.xai.grok-4.7", 2.00, 6.00, "xAI", "billed by AWS", False),
    "glm-5":             ("zai.glm-5", 1.00, 3.20, "Z.AI", "billed by AWS", False),
    "glm-5.3":           ("global.zai.glm-5.3", 1.68, 5.28, "Z.AI", "billed by AWS; limited to eligible customers", False),
    "deepseek-v3.2":     ("deepseek.v3.2", 0.62, 1.85, "DeepSeek", "billed by AWS", False),
    "kimi-k2.5":         ("moonshotai.kimi-k2.5", 0.60, 3.00, "Moonshot AI", "billed by AWS", False),
}

SYSTEM = ("You are a careful reader helping with a research study of fiction writing. You compare two pieces of story text, "
          "called A and B, and answer a few fixed questions about them. Judge only the writing in front of you. "
          "The texts come from an online forum for short fiction and from experiments; some are rough, and some contain mature themes.")

QUESTIONS = """- difference: one sentence of at most 25 words naming the most important difference between A and B.
- language: which has the more correct and cleaner language (grammar, spelling, word choice)? A, B or same.
- events: in which does more happen in the story (events, decisions, turns), as opposed to description or reflection? A, B or same.
- dialogue: which has more spoken dialogue? A, B or same.
- better: which one would more readers of an online fiction forum prefer and upvote? A or B. You must choose one."""

CONT = """Below is the opening of a story, followed by two different continuations of it, A and B.

Each continuation starts exactly where the opening stops, so it may begin in the middle of a sentence or even of a word. Each was cut off after a fixed length, so it may stop mid-sentence. Hold neither of these against a continuation.

<opening>
{opening}
</opening>

<continuation_A>
{a}
</continuation_A>

<continuation_B>
{b}
</continuation_B>

Answer these five questions about the two continuations, in this order:
""" + QUESTIONS

WHOLE = """Below are two short stories, A and B, written by different authors in answer to the same writing prompt on an online fiction forum.

<writing_prompt>
{prompt}
</writing_prompt>

<story_A>
{a}
</story_A>

<story_B>
{b}
</story_B>

Answer these five questions about the two stories, in this order:
""" + QUESTIONS

JSON_NOTE = ('\n\nReply with one JSON object and nothing else, with exactly these keys in this order: '
             '"difference" (a string), "language", "events", "dialogue" (each "A", "B" or "same"), "better" ("A" or "B").')

ABS = {"type": "string", "enum": ["A", "B", "same"]}
SCHEMA = {"type": "object",
          "properties": {"difference": {"type": "string"}, "language": ABS, "events": ABS, "dialogue": ABS, "better": {"type": "string", "enum": ["A", "B"]}},
          "required": ["difference", "language", "events", "dialogue", "better"], "additionalProperties": False}
KEYS = list(SCHEMA["properties"])


def load_env():
    """Settings from the file .env in the project folder (lines NAME=value), for names that are not set already.
    Returns the names it set. Values are never printed or written anywhere by this script."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    names = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v
                names.append(k)
    return names


def prompt_of(c):
    if c["set"] == "votes":
        return WHOLE.format(prompt=c.get("prompt", "").strip(), a=c["a"].strip(), b=c["b"].strip())
    return CONT.format(opening=c["opening"], a=c["a"], b=c["b"])


def read_answer(text):
    """The judge's JSON answer as a dict, or None if it cannot be read. Tolerates text around the object."""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        a = json.loads(text[i:j + 1])
    except ValueError:
        return None
    norm = lambda v: {"a": "A", "b": "B", "same": "same"}.get(str(v).strip().lower())
    out = {"difference": " ".join(str(a.get("difference", "")).split())}
    for k in ("language", "events", "dialogue", "better"):
        out[k] = norm(a.get(k))
    return out if out["better"] in ("A", "B") and all(out[k] for k in ("language", "events", "dialogue")) else None


# ---------------------------------------------------------------- Claude through the Anthropic SDK

def make_messages_client(args):
    import anthropic
    return anthropic.Anthropic(max_retries=8, timeout=180.0), args.model       # on the Claude API the judge's name is the model ID


def ask_messages(client, model_id, c, args, state):
    import anthropic
    try:
        r = client.messages.create(model=model_id, max_tokens=args.max_tokens, system=SYSTEM,
                                   messages=[{"role": "user", "content": prompt_of(c)}],
                                   output_config={"effort": args.effort, "format": {"type": "json_schema", "schema": SCHEMA}})
    except anthropic.RateLimitError as e:                      # the SDK has already retried with backoff
        return {"error": "rate_limited", "detail": str(e)[:200]}
    except anthropic.APIStatusError as e:
        return {"error": f"http_{e.status_code}", "detail": str(e)[:300]}
    except anthropic.APIConnectionError as e:
        return {"error": "connection", "detail": str(e)[:200]}
    out = {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens, "stop_reason": r.stop_reason}
    if r.stop_reason == "refusal":
        return {**out, "error": "refusal", "detail": getattr(getattr(r, "stop_details", None), "category", None)}
    text = next((b.text for b in r.content if b.type == "text"), "")
    ans = read_answer(text)
    return {**out, **ans} if ans else {**out, "error": "unreadable_answer", "detail": text[:200]}


# ---------------------------------------------------------------- every other model through Bedrock's Converse call

def make_converse_client(args):
    import boto3
    from botocore.config import Config
    # the first request with an answer format can take up to about 90 s while Bedrock prepares it
    return boto3.client("bedrock-runtime", region_name=args.region,
                        config=Config(read_timeout=240, connect_timeout=20, retries={"max_attempts": 8, "mode": "adaptive"}))


def ask_converse(client, model_id, c, args, state):
    """state["level"]: 0 = send the answer format and an effort level, 1 = the format only, 2 = neither (the prompt alone asks
    for JSON). A model that rejects a request moves one level up, and the level is kept for the rest of the run."""
    from botocore.exceptions import BotoCoreError, ClientError
    fmt = {"textFormat": {"type": "json_schema", "structure": {"jsonSchema": {"schema": json.dumps(SCHEMA), "name": "comparison"}}}}
    kw = dict(modelId=model_id, system=[{"text": SYSTEM}], inferenceConfig={"maxTokens": args.max_tokens},
              messages=[{"role": "user", "content": [{"text": prompt_of(c) + JSON_NOTE}]}])
    while True:
        level = state.get("level", 0)
        if level >= 2:
            kw.pop("outputConfig", None)
        else:
            kw["outputConfig"] = {**fmt, "effort": args.effort} if level == 0 else fmt
        try:
            r = client.converse(**kw)
            break
        except ClientError as e:
            code, msg = e.response.get("Error", {}).get("Code", "ClientError"), str(e)[:300]
            if code == "ValidationException" and level < 2:
                state["level"] = max(state.get("level", 0), level + 1)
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
    ans = read_answer(text)
    return {**out, **ans} if ans else {**out, "error": "unreadable_answer", "detail": text[:200]}


def check(args):
    """One tiny request to every judge: which ones can this account use? Costs a fraction of a cent in all."""
    from botocore.exceptions import BotoCoreError, ClientError
    client = make_converse_client(args)

    def one(name):
        try:
            r = client.converse(modelId=JUDGES[name][0], inferenceConfig={"maxTokens": 64},
                                messages=[{"role": "user", "content": [{"text": "Reply with the single word: ready"}]}])
            text = " ".join("".join(b.get("text", "") for b in r["output"]["message"]["content"]).split())
            return name, "available", f'answered "{text[:30]}"'
        except ClientError as e:
            code, msg = e.response.get("Error", {}).get("Code", "ClientError"), e.response.get("Error", {}).get("Message", "")
            ok = code in ("ThrottlingException", "ValidationException", "ModelTimeoutException", "ServiceUnavailableException")
            return name, "reachable, but this request failed" if ok else "NOT available", f"{code}: {' '.join(msg.split())[:150]}"
        except BotoCoreError as e:
            return name, "no connection", str(e)[:150]

    with ThreadPoolExecutor(len(JUDGES)) as pool:
        got = dict((n, (st, d)) for n, st, d in pool.map(one, JUDGES))
    print(f"{'judge':<19}{'lab':<13}{'billed':<13}status")
    for name, (mid, pi, po, lab, note, eff) in JUDGES.items():
        st, d = got[name]
        print(f"{name:<19}{lab:<13}{'Marketplace' if 'Marketplace' in note else 'AWS':<13}{st} | {d}")
    print(f"region {args.region}. 'NOT available' with AccessDenied means the account may not use that model; a wrong key fails for every model.")
    print("Claude 4.6 models can answer this check and still refuse real requests until Anthropic's use-case form has been submitted in the Bedrock console.")


def fake(c, args):
    """A made-up answer for --dry-run: no model is called and nothing is spent."""
    h = int(hashlib.md5(c["id"].encode()).hexdigest(), 16)
    pick = lambda i, opts: opts[(h >> (4 * i)) % len(opts)]
    text = json.dumps({"difference": "(made-up answer of the dry run)", "language": pick(1, ["A", "B", "same"]), "events": pick(2, ["a", "B", "Same"]),
                       "dialogue": pick(3, ["A", "B", "same"]), "better": pick(0, "AB")})
    return {"input_tokens": len(prompt_of(c)) // 3, "output_tokens": 200, "stop_reason": "end_turn", **read_answer("Here it is: " + text)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="claude-opus-5-5", help="a judge from --list")
    ap.add_argument("--list", action="store_true", help="show the judges and stop")
    ap.add_argument("--check", action="store_true", help="send one tiny request to every judge and show which ones this account can use")
    ap.add_argument("--platform", choices=["bedrock", "anthropic"], default="bedrock", help="'anthropic' = the Claude API directly, Claude models only")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-2"))
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"], help="Claude 4.7 and later: how much it thinks before answering")
    ap.add_argument("--sets", default="votes,steer,human", help="which sets, in this order")
    ap.add_argument("--limit", type=int, default=0, help="answer at most this many new comparisons (spread over the sets)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reverse", action="store_true", help="start from the end of the list (a second run of the same judge can then help the first)")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--max-cost", type=float, default=60.0, help="stop when this run has spent about this many dollars")
    ap.add_argument("--dry-run", action="store_true", help="made-up answers, no model call, nothing spent; writes to answers_dryrun.jsonl")
    args = ap.parse_args()
    got = load_env()
    if got and not args.list:
        print("read from .env:", ", ".join(got))
    if "AWS_REGION" in got and args.region != os.environ["AWS_REGION"]:
        args.region = os.environ["AWS_REGION"]

    if args.list:
        print(f"{'judge':<19}{'lab':<13}{'$ in':>7}{'$ out':>8}  note")
        for k, (mid, pi, po, lab, note, eff) in JUDGES.items():
            print(f"{k:<19}{lab:<13}{pi:>7.2f}{po:>8.2f}  {note}")
        print("prices: US dollars per million tokens. One full run is about 3 to 4 million tokens in and under 1 million out.")
        return
    if args.check:
        return check(args)
    assert args.model in JUDGES, f"unknown judge {args.model}: see --list"
    model_id, p_in, p_out, lab, note, takes_effort = JUDGES[args.model]
    assert args.platform == "bedrock" or lab == "Anthropic", "--platform anthropic works only for Claude models"

    C = [json.loads(l) for l in open(f"{OUT}/comparisons.jsonl")]
    path = f"{OUT}/answers_{'dryrun' if args.dry_run else args.model}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {r["id"] for r in map(json.loads, open(path)) if "error" not in r}
    sets = args.sets.split(",")
    todo = [c for s in sets for c in C if c["set"] == s and c["id"] not in done]
    if args.reverse:
        todo = todo[::-1]
    if args.limit:                                             # a test should touch every set
        per = max(1, args.limit // len(sets))
        todo = [c for s in sets for c in [x for x in todo if x["set"] == s][:per]]
    print(f"{len(C)} comparisons, {len(done)} answered before, {len(todo)} to ask now | judge {args.model} ({lab}; {note})"
          + (" | DRY RUN: nothing is spent" if args.dry_run else ""))
    if not todo:
        return
    if args.dry_run:
        ask = lambda c: fake(c, args)
    elif args.platform == "anthropic":
        client, mid = make_messages_client(args)
        state = {}
        ask = lambda c: ask_messages(client, mid, c, args, state)
    else:
        client, state = make_converse_client(args), {"level": 0 if takes_effort else 1}
        ask = lambda c: ask_converse(client, model_id, c, args, state)

    lock, t0 = threading.Lock(), time.time()
    tot = {"in": 0, "out": 0, "ok": 0, "bad": 0, "stop": False}
    cost = lambda: (tot["in"] * p_in + tot["out"] * p_out) / 1e6

    def work(c):
        if tot["stop"]:
            return None
        return {"id": c["id"], "set": c["set"], "a_is": c["a_is"], "judge": args.model, **ask(c)}

    with open(path, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        for i, fut in enumerate(as_completed([pool.submit(work, c) for c in todo])):
            r = fut.result()
            if r is None:
                continue
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                tot["in"] += r.get("input_tokens", 0)
                tot["out"] += r.get("output_tokens", 0)
                tot["ok" if "error" not in r else "bad"] += 1
                if "error" in r and tot["bad"] <= 5:
                    print(f"   problem with {r['id']}: {r['error']} | {r.get('detail')}")
                if tot["ok"] == 0 and tot["bad"] >= 8 and not tot["stop"]:
                    tot["stop"] = True
                    print("   the first 8 requests all failed: stopping. Check the key, the region and that your account can use this model.")
                if not args.dry_run and cost() >= args.max_cost and not tot["stop"]:
                    tot["stop"] = True
                    print(f"   reached the limit of ${args.max_cost:.0f}: stopping; run again with a higher --max-cost to go on")
                if (i + 1) % 100 == 0:
                    print(f"   {i + 1} of {len(todo)} | ${cost():.2f} so far | {time.time() - t0:.0f}s", flush=True)

    n = tot["ok"] + tot["bad"]
    if not args.dry_run and args.platform == "bedrock" and state.get("dropped"):
        print(f"note: the model did not take {['the effort level', 'the fixed answer format'][min(state['level'], 2) - 1]}"
              f" (first message: {state['dropped'][0][:160]}); the run went on without it.")
    print(f"answered {tot['ok']}, problems {tot['bad']} | tokens in {tot['in']:,}, out {tot['out']:,} | {time.time() - t0:.0f}s")
    if n and tot["ok"]:
        left = sum(1 for c in C if c["id"] not in done) - tot["ok"]
        print(f"cost of this run at the listed prices: ${cost():.2f} (${cost() / n:.4f} per comparison). "
              f"Comparisons still unanswered by this judge: {left}; at this rate about ${left * cost() / n:.0f}."
              + (" [dry run: placeholder token counts, not a real price]" if args.dry_run else ""))
        if args.limit and not args.dry_run:
            print("note: a small test over-weights the whole-story set, which is the longest; the true total is usually lower than this estimate.")
    print(f"answers are in {path}")


if __name__ == "__main__":
    main()
