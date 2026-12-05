"""Late novelty against the vote and against the judges' plot answers, on the SAME pairs.

Written 2026-12-03 evening, after the order run's results were read (so this is a follow-up, not a measure fixed before
the run). Specification fixed before this script was first run:

- Measure: late novelty = "path: novelty, late minus early" as written minus shuffled (results/litbench_order/measures.csv),
  in SD units over the stories read both ways, as in litbench_order_analysis.py.
- Pairs: the judged pairs of the claims run. For each plot question, the pairs where the two-judge panel picks a side.
  Main set: the 500 new pairs (the confirmation set). Also reported: the 500 earlier pairs and all 1,000.
- Two choices on the same pairs: (a) the vote winner, (b) the story the panel says has more of the property.
- Model: logistic regression of the choice on the differences in late novelty, log word count and the story probe's
  score (sae_mean), as in the order run. Number: the late-novelty coefficient per SD.
- Test: coefficient for the panel minus coefficient for the vote, interval from 2,000 resamples of prompts (both
  coefficients from the same resample, so the interval is paired).
- Questions: tension that builds, a clear turning point, the eight together. All three are reported.

Run: PYTHONPATH=src .venv/bin/python src/litbench_order_samepairs.py
Output: results/litbench_order/samepairs.json and log_samepairs.txt
"""
import json

import numpy as np
import pandas as pd

from litbench_order_analysis import CLAIMS, JUDGES, OUT, SEED, Data, logit_coef, zs

QUESTIONS = ["tension", "turning", "together"]


def main():
    data = Data()
    at = {k: i for i, k in enumerate(data.keys)}
    both = np.arange(data.B)
    M = pd.read_csv(f"{OUT}/measures.csv").set_index("key").reindex(data.keys)
    nov = M["path: novelty, late minus early, as written"].to_numpy() - M["path: novelty, late minus early, shuffled"].to_numpy()
    feats = [zs(nov, both), zs(data.run.log_words, both), zs(data.sc.sae_mean.to_numpy(), both)]

    items = json.load(open(f"{CLAIMS}/items.json"))
    ids = [x["id"] for x in items]
    P = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k not in ("a", "b", "prompt")} for l in open(f"{CLAIMS}/pairs.jsonl")])
    ans = {j: {r["id"]: r for r in map(json.loads, open(f"{CLAIMS}/answers_{j}.jsonl")) if "error" not in r} for j in JUDGES}
    P = P[P.id.isin(set.intersection(*[set(a) for a in ans.values()]))].reset_index(drop=True)
    code = {"A": 1, "B": -1, "same": 0}
    flip = np.where((P.a_is == "winner").to_numpy(), 1, -1)[:, None]
    panel = np.sign(sum(np.array([[code[ans[j][i][p]] for p in ids] for i in P.id]) for j in JUDGES)) * flip   # +1: winner has more
    plot = [x for x in items if x["kind"] == "plot"]
    cols = {x["property"]: panel[:, ids.index(x["id"])] for x in plot}
    cols["the eight together"] = np.sign(np.column_stack(list(cols.values())).sum(1))
    iw, il = P.winner_key.map(at).to_numpy(), P.loser_key.map(at).to_numpy()
    Dwl = np.column_stack([f[iw] - f[il] for f in feats])           # winner minus loser
    ok_rows = np.isfinite(Dwl).all(1)

    lines, res = [], {}
    say = lambda s: (print(s, flush=True), lines.append(s))
    say("Late novelty (as written minus shuffled) against the vote and the panel's plot answer, on the same pairs.")
    say("Coefficient per SD of late novelty, with log words and the probe's score held fixed. Intervals: 2,000 prompt resamples, paired.\n")
    for prop, t in cols.items():
        if not any(q in prop for q in QUESTIONS):
            continue
        for label, m in [("500 new pairs", ~P.judged_before.to_numpy()), ("500 earlier pairs", P.judged_before.to_numpy()), ("all 1,000", np.ones(len(P), bool))]:
            use = m & (t != 0) & ok_rows
            Dv = Dwl[use]                                            # vote: the winner is the picked story
            Dp = Dwl[use] * t[use][:, None]                          # panel: the story with more is the picked story
            g = P.group.to_numpy()[use]
            uniq, inv = np.unique(g, return_inverse=True)
            members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
            rng = np.random.default_rng(SEED)
            bv, bp = logit_coef(Dv)[0], logit_coef(Dp)[0]
            sv, sp, sd = [], [], []
            for _ in range(2000):
                idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
                a, b = logit_coef(Dv[idx])[0], logit_coef(Dp[idx])[0]
                sv.append(a); sp.append(b); sd.append(b - a)
            pc = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            agree = float((t[use] > 0).mean())
            r = {"n": int(use.sum()), "panel_agrees_with_vote": agree, "vote_coef": float(bv), "vote_ci": pc(sv),
                 "panel_coef": float(bp), "panel_ci": pc(sp), "panel_minus_vote": float(bp - bv), "diff_ci": pc(sd)}
            res.setdefault(prop, {})[label] = r
            say(f"{prop[:44]:44s} {label:17s} n {r['n']:4d} (panel picks the winner in {100 * agree:4.1f}%) | "
                f"vote {bv:+.3f} [{r['vote_ci'][0]:+.3f}, {r['vote_ci'][1]:+.3f}] | panel {bp:+.3f} [{r['panel_ci'][0]:+.3f}, {r['panel_ci'][1]:+.3f}] | "
                f"panel minus vote {bp - bv:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]")
        say("")
    json.dump(res, open(f"{OUT}/samepairs.json", "w"), indent=1)
    open(f"{OUT}/log_samepairs.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
