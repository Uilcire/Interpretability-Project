"""Plot or prose? Analysis of the blind test (src/litbench_blind.py).

This script was written on 4 December 2026 while the judges were running and before any of their answers was read.
What is fixed in advance:

  plot, main measure    "the eight together": for each of the eight plot properties the panel's answer (the two judges
                        together; a tie or a disagreement counts as no side), then the story that has more of the eight.
                        The same rule as for the full-text answers in src/litbench_claims_analysis.py.
  prose, main measure   the panel's answer to "correct, clean language", worded as on the full text. "Good writing at
                        the level of the sentence" is a second measure.
  "same"                reported two ways: among the pairs where the panel picks a side, and with a pair without a side
                        counted as half.
  intervals             95%, from resampling pairs 2,000 times (one pair per writing prompt); both judges' answers of a
                        pair stay together. Each judge is also reported alone.
  reading               the models in parts 4 and 5 show what goes with what, with the rest held fixed. They are not causes.

Parts
  1  Is the winner the story with more of it? Full text, outline only, sentences only.
  2  The forced choice "which would more readers upvote": accuracy against the vote in each view.
  3  Echo check: does a judge's full-text plot answer follow the plot (outline) or the prose (sentences)?
  4  When blind plot and blind prose point to different stories, who won?
  5  One model of the vote; and what the blind answers add to the story probe.
  6  Controls: length of the outline and of the sample, notes to readers, order of A and B.
  7  A few pairs to read (examples.md).

    PYTHONPATH=src .venv/bin/python -I src/litbench_blind_analysis.py

Reads results/litbench_blind/, results/litbench_claims/, results/litbench_judge/, results/litbench_probe/scores.csv.
Writes results/litbench_blind/: results.json, log_analysis.txt, examples.md.
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict

import litbench_claims_conflict as cc

RES = os.environ.get("CS230_RESULTS", "results")
OUT = os.environ.get("CS230_BLIND_DIR", f"{RES}/litbench_blind")
JUDGES = cc.JUDGES
WRITER = "deepseek-v3.2"
SEED = 0
CODE = {"A": 1, "B": -1, "same": 0}
OUTSIDE = re.compile(r"(?i)\bauthor'?s?\b|\breaders?\b|\bforum\b|\bsubreddit\b|\breddit\b|\bupvot|\bposted\b|\bthe story (ends|concludes) by")
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LINES.append(s)


def pct(c):
    return "too few" if c is None else f"{100 * c[0]:.1f}% [{100 * c[1]:.1f}, {100 * c[2]:.1f}]"


def pts(c):
    return f"{100 * c[0]:+.1f} [{100 * c[1]:+.1f}, {100 * c[2]:+.1f}]"


def answers(arm, swapped=False):
    out = {}
    for j in JUDGES:
        path = f"{OUT}/answers_{arm}{'_swapped' if swapped else ''}_{j}.jsonl"
        out[j] = {r["id"]: r for r in map(json.loads, open(path)) if "error" not in r} if os.path.exists(path) else {}
    return out


def main():
    rng = np.random.default_rng(SEED)
    items, ids, P, each_full, panel_full, logw, flip = cc.load()          # full-text answers; +1 means the winner has more
    plot_ids = [x["id"] for x in items if x["kind"] == "plot"]
    plot_names = {x["id"]: x["property"] for x in items if x["kind"] == "plot"}
    lang_id = next(x["id"] for x in items if x["kind"] == "style" and "language" in x["property"])
    A_plot, A_prose = answers("plot"), answers("prose")
    keep = np.array([all(p["id"] in A[j] for A in (A_plot, A_prose) for j in JUDGES) for p in P])
    say(f"{len(P)} pairs with full-text answers of both judges; {keep.sum()} of them also have both blind answers of both judges")
    P = [p for p, k in zip(P, keep) if k]
    each_full = {j: v[keep] for j, v in each_full.items()}
    panel_full, logw, flip = panel_full[keep], logw[keep], flip[keep]
    n = len(P)
    res = dict(n_pairs=n, note="planned after the full-text answers were read; analysis written before the blind answers were read")

    def ci(fn, m=n):
        return cc.ci(fn, m, rng)

    def side(A, j, k):                     # one judge's answer to question k, +1 = the winner
        return np.array([CODE[A[j][p["id"]][k]] * (1 if A[j][p["id"]]["a_is"] == "winner" else -1) for p in P])

    # ---- the measures, each as +1 (winner), 0 (no side), -1 (loser)
    full, blind = {}, {}
    for j in JUDGES + ["panel"]:
        f = panel_full if j == "panel" else each_full[j]
        full[j] = {"plot": np.sign(f[:, [ids.index(i) for i in plot_ids]].sum(1)), "plot_sum": f[:, [ids.index(i) for i in plot_ids]].sum(1),
                   "language": f[:, ids.index(lang_id)], **{i: f[:, ids.index(i)] for i in plot_ids}}
    per = {j: {**{i: side(A_plot, j, i) for i in plot_ids}, "better_outline": side(A_plot, j, "better"),
               "language": side(A_prose, j, "language"), "writing": side(A_prose, j, "writing"), "better_sentences": side(A_prose, j, "better")} for j in JUDGES}
    for j in JUDGES + ["panel"]:
        g = {k: (np.sign(sum(per[x][k] for x in JUDGES)) if j == "panel" else per[j][k]) for k in per[JUDGES[0]]}
        g["plot_sum"] = np.column_stack([g[i] for i in plot_ids]).sum(1)
        g["plot"] = np.sign(g["plot_sum"])
        blind[j] = g

    def winner_has_more(t):
        use = t != 0
        return dict(picks_a_side=int(use.sum()), no_side=float(1 - use.mean()),
                    among_sides=ci(lambda i: (t[i][t[i] != 0] == 1).mean()), ties_as_half=ci(lambda i: ((t[i] + 1) / 2).mean()))

    say("\n== 1. Is the winner the story with more of it? ==")
    say("(share among pairs where a side is picked | with a pair without a side counted as half | share of pairs without a side)")
    res["winner_has_more"] = {}
    rows = [("plot, the eight together: full text", full, "plot"), ("plot, the eight together: OUTLINE ONLY", blind, "plot"),
            ("clean language: full text", full, "language"), ("clean language: SENTENCES ONLY", blind, "language"),
            ("sentence-level writing: SENTENCES ONLY", blind, "writing")]
    rows += [(f"   {plot_names[i]}: {v}", src, i) for i in plot_ids for v, src in (("full text", full), ("OUTLINE ONLY", blind))]
    for name, src, k in rows:
        res["winner_has_more"][name.strip()] = {}
        for j in ["panel"] + JUDGES:
            r = winner_has_more(src[j][k])
            res["winner_has_more"][name.strip()][j] = r
            if j == "panel" or not name.startswith("   "):
                say(f"{name:<78} {j:<10} {pct(r['among_sides'])} | {pct(r['ties_as_half'])} | no side {r['no_side']:.0%}")
    d = lambda a, b: ci(lambda i: ((a[i] + 1) / 2).mean() - ((b[i] + 1) / 2).mean())
    res["differences_ties_as_half"] = {
        "plot: outline only minus full text": d(blind["panel"]["plot"], full["panel"]["plot"]),
        "language: sentences only minus full text": d(blind["panel"]["language"], full["panel"]["language"]),
        "sentences-only language minus outline-only plot": d(blind["panel"]["language"], blind["panel"]["plot"]),
        "sentences-only writing minus outline-only plot": d(blind["panel"]["writing"], blind["panel"]["plot"])}
    for k, v in res["differences_ties_as_half"].items():
        say(f"difference, {k}: {pts(v)} points")

    say("\n== 2. The forced choice 'which would more readers prefer and upvote': how often it is the winner ==")
    res["forced_choice"] = {}
    hit = {v: np.mean([(per[j][f"better_{v}"] == 1).astype(float) for j in JUDGES], 0) for v in ("outline", "sentences")}     # mean of the two judges
    for v in ("outline", "sentences"):
        r = {"mean of the two judges": ci(lambda i: hit[v][i].mean()), **{j: ci(lambda i, j=j: (per[j][f"better_{v}"][i] == 1).mean()) for j in JUDGES},
             "judges agree": float((per[JUDGES[0]][f"better_{v}"] == per[JUDGES[1]][f"better_{v}"]).mean())}
        both = per[JUDGES[0]][f"better_{v}"] == per[JUDGES[1]][f"better_{v}"]
        r["when the judges agree"] = ci(lambda i: (per[JUDGES[0]][f"better_{v}"][i][both[i]] == 1).mean())
        res["forced_choice"][f"{v} only, all pairs"] = r
        say(f"{v} only, {n} pairs: mean of the two judges {pct(r['mean of the two judges'])} | " + " | ".join(f"{j} {pct(r[j])}" for j in JUDGES)
            + f" | judges agree in {r['judges agree']:.0%}, then {pct(r['when the judges agree'])}")
    res["forced_choice"]["sentences minus outline, all pairs"] = ci(lambda i: (hit["sentences"][i] - hit["outline"][i]).mean())
    say(f"sentences only minus outline only: {pts(res['forced_choice']['sentences minus outline, all pairs'])} points")
    # the earlier run: the same question on the whole stories, for the 500 earlier pairs
    W = {j: {r["id"]: r for r in map(json.loads, open(f"{RES}/litbench_judge/answers_{j}.jsonl")) if "error" not in r and r.get("set") == "votes"} for j in JUDGES}
    e = np.array([all(p["id"] in W[j] for j in JUDGES) for p in P])
    ie = np.flatnonzero(e)
    whole = np.mean([[(1.0 if (W[j][P[i]["id"]]["better"] == "A") == (W[j][P[i]["id"]]["a_is"] == "winner") else 0.0) for i in ie] for j in JUDGES], 0)
    r = {"n": int(len(ie)), "whole story": ci(lambda i: whole[i].mean(), len(ie)), "outline only": ci(lambda i: hit["outline"][ie][i].mean(), len(ie)),
         "sentences only": ci(lambda i: hit["sentences"][ie][i].mean(), len(ie)),
         "whole minus outline": ci(lambda i: (whole[i] - hit["outline"][ie][i]).mean(), len(ie)),
         "whole minus sentences": ci(lambda i: (whole[i] - hit["sentences"][ie][i]).mean(), len(ie)),
         "sentences minus outline": ci(lambda i: (hit["sentences"][ie][i] - hit["outline"][ie][i]).mean(), len(ie))}
    res["forced_choice"]["the earlier pairs, same question on the whole story"] = r
    say(f"the {len(ie)} earlier pairs (mean of the two judges): whole story {pct(r['whole story'])} | outline only {pct(r['outline only'])} | sentences only {pct(r['sentences only'])}")
    say(f"   whole minus outline {pts(r['whole minus outline'])} | whole minus sentences {pts(r['whole minus sentences'])} | sentences minus outline {pts(r['sentences minus outline'])}")

    say("\n== 3. Echo check: what does a full-text plot answer follow? ==")
    def agree(a, b):
        use = (a != 0) & (b != 0)
        return dict(n=int(use.sum()), same_story=ci(lambda i: (a[i] == b[i])[(a[i] != 0) & (b[i] != 0)].mean()))
    fp, fl = full["panel"]["plot"], full["panel"]["language"]
    bp, bl, bw = blind["panel"]["plot"], blind["panel"]["language"], blind["panel"]["writing"]
    res["agreement"] = {"full-text plot and outline-only plot": agree(fp, bp), "full-text plot and sentences-only language": agree(fp, bl),
                        "full-text plot and sentences-only writing": agree(fp, bw), "full-text language and sentences-only language": agree(fl, bl),
                        "full-text language and outline-only plot": agree(fl, bp), "outline-only plot and sentences-only language": agree(bp, bl),
                        "outline-only plot and sentences-only writing": agree(bp, bw), "full-text plot and full-text language": agree(fp, fl)}
    for k, v in res["agreement"].items():
        say(f"{k}: same story in {pct(v['same_story'])} of {v['n']} pairs")
    for i in plot_ids:
        v = agree(full["panel"][i], blind["panel"][i])
        res["agreement"][f"{plot_names[i]}: full text and outline"] = v
        say(f"   {plot_names[i]}: full text and outline pick the same story in {pct(v['same_story'])} of {v['n']}")

    def zcols(*cols):                      # as the judges saw the pair (A, B), standardised
        F = np.column_stack(cols) * flip[:, None]
        sd = F.std(0)
        return (F - F.mean(0)) / np.where(sd > 0, sd, 1.0)

    def coefs(F, y, names, use=None, reps=1000):
        idx = np.arange(len(y)) if use is None else np.flatnonzero(use)
        fit = lambda i: LogisticRegression(C=1e6, max_iter=3000).fit(F[i], y[i]).coef_[0]
        full_ = fit(idx)
        boot = []
        for _ in range(reps):
            i = idx[rng.integers(0, len(idx), len(idx))]
            if len(set(y[i])) == 2:
                boot.append(fit(i))
        boot = np.array(boot)
        return {nm: [float(full_[k]), float(np.percentile(boot[:, k], 2.5)), float(np.percentile(boot[:, k], 97.5))] for k, nm in enumerate(names)}

    y_full = (full["panel"]["plot"] * flip == 1).astype(int)             # the full-text plot answer says A
    names3 = ["outline-only plot (sum of 8)", "sentences-only language", "sentences-only writing", "log length of the story"]
    F3 = zcols(blind["panel"]["plot_sum"], bl, bw, logw)
    res["what_the_full_text_plot_answer_follows"] = coefs(F3, y_full, names3, use=full["panel"]["plot"] != 0)
    say("one model of the full-text plot answer (per standard deviation; pairs where it picks a side):")
    for k, v in res["what_the_full_text_plot_answer_follows"].items():
        say(f"   {k}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]")

    say("\n== 4. Blind plot and blind prose point to different stories: who won? (share: the prose side) ==")
    res["conflict"] = {}
    for name, t in (("clean language", bl), ("sentence-level writing", bw)):
        use = bp * t == -1
        c = ci(lambda i: (t[i][bp[i] * t[i] == -1] == 1).mean()) if use.sum() >= 20 else None
        res["conflict"][f"outline plot against sentences {name}"] = dict(n=int(use.sum()), prose_side_wins=c)
        say(f"outline-only plot against sentences-only {name}: {use.sum()} pairs; the prose side won in {pct(c)}")
    for name, t, other in (("outline-only plot, among pairs with sentences-only language tied", bp, bl), ("sentences-only language, among pairs with outline-only plot tied", bl, bp)):
        use = (other == 0) & (t != 0)
        c = ci(lambda i: (t[i][(other[i] == 0) & (t[i] != 0)] == 1).mean()) if use.sum() >= 20 else None
        res["conflict"][name] = dict(n=int(use.sum()), winner_has_more=c)
        say(f"{name}: {use.sum()} pairs; the winner has more in {pct(c)}")

    say("\n== 5. One model of the vote, and what the blind answers add to the story probe ==")
    y = (flip == 1).astype(int)
    O = {r["key"]: r for r in map(json.loads, open(f"{OUT}/outlines_{WRITER}.jsonl")) if "error" not in r}
    ow = lambda k: sum(len(e.split()) for e in O[k]["events"]) + len(O[k]["ending"].split())
    log_outline = np.array([np.log(ow(p["winner_key"]) / ow(p["loser_key"])) for p in P])
    S = {r["id"]: r for r in map(json.loads, open(f"{OUT}/samples.jsonl"))}
    sw = lambda p, who: S[p["id"]]["a_words" if (p["a_is"] == who) else "b_words"]
    log_sample = np.array([np.log(sw(p, "winner") / sw(p, "loser")) for p in P])
    sc = pd.read_csv(f"{RES}/litbench_probe/scores.csv", usecols=["key", "sae_mean"]).set_index("key")
    probe = sc.sae_mean.reindex([p["winner_key"] for p in P]).to_numpy() - sc.sae_mean.reindex([p["loser_key"] for p in P]).to_numpy()
    assert not np.isnan(probe).any()
    res["vote_model"] = {}
    for label, cols, nm in (("blind plot and blind language", [blind["panel"]["plot_sum"], bl], names3[:2]),
                            ("blind plot, language, writing", [blind["panel"]["plot_sum"], bl, bw], names3[:3]),
                            ("with the lengths", [blind["panel"]["plot_sum"], bl, bw, logw, log_outline, log_sample], names3 + ["log length of the outline", "log length of the sample"]),
                            ("with the story probe", [blind["panel"]["plot_sum"], bl, bw, logw, probe], names3 + ["story probe"]),
                            ("full-text answers, for comparison", [full["panel"]["plot_sum"], fl], ["full-text plot (sum of 8)", "full-text language"])):
        res["vote_model"][label] = coefs(zcols(*cols), y, nm)
        say(f"model with {label} (per standard deviation):")
        for k, v in res["vote_model"][label].items():
            say(f"   {k}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]")
    res["held_out"] = {}
    hits = {}
    sets = {"story probe alone": [probe], "probe + outline plot": [probe, blind["panel"]["plot_sum"]], "probe + sentences language": [probe, bl],
            "probe + sentences writing": [probe, bw], "probe + outline plot + sentences language + writing": [probe, blind["panel"]["plot_sum"], bl, bw],
            "outline plot alone": [blind["panel"]["plot_sum"]], "sentences language + writing alone": [bl, bw],
            "outline plot + sentences language + writing, no probe": [blind["panel"]["plot_sum"], bl, bw]}
    for label, cols in sets.items():
        pred = cross_val_predict(LogisticRegression(max_iter=3000), zcols(*cols), y, cv=KFold(5, shuffle=True, random_state=SEED))
        hits[label] = (pred == y).astype(float)
        res["held_out"][label] = ci(lambda i, h=hits[label]: h[i].mean())
        say(f"held-out accuracy (5 folds), {label}: {pct(res['held_out'][label])}")
    for label in list(sets)[1:5]:
        dd = hits[label] - hits["story probe alone"]
        res["held_out"][label + " minus probe alone"] = ci(lambda i, dd=dd: dd[i].mean())
        say(f"   {label} minus probe alone: {pts(res['held_out'][label + ' minus probe alone'])} points")

    say("\n== 6. Controls ==")
    res["controls"] = {}
    res["controls"]["winner has the longer outline"] = ci(lambda i: ((np.sign(log_outline[i]) + 1) / 2).mean())
    res["controls"]["winner has the longer sample"] = ci(lambda i: ((np.sign(log_sample[i]) + 1) / 2).mean())
    res["controls"]["winner is the longer story"] = ci(lambda i: ((np.sign(logw[i]) + 1) / 2).mean())
    for k in ("winner has the longer outline", "winner has the longer sample", "winner is the longer story"):
        say(f"{k}: {pct(res['controls'][k])}")
    for name, t, L in (("outline-only plot goes to the longer outline", bp, log_outline), ("outline-only plot goes to the longer story", bp, logw),
                       ("sentences-only language goes to the longer story", bl, logw), ("full-text plot goes to the longer story", fp, logw)):
        use = (t != 0) & (L != 0)
        res["controls"][name] = dict(n=int(use.sum()), share=ci(lambda i: (np.sign(L[i]) == t[i])[(t[i] != 0) & (L[i] != 0)].mean()) if use.sum() >= 20 else None)
        say(f"{name}: {pct(res['controls'][name]['share'])} of {use.sum()} pairs")
    med = np.median([ow(k) for p in P for k in (p["winner_key"], p["loser_key"])])
    say(f"words in an outline: median {med:.0f}; in a pair the two outlines differ by a median of {np.median(np.abs(np.exp(np.abs(log_outline)) - 1)):.0%}")
    # notes to readers and outlines that speak of the author or the readers
    notes = np.array([S[p["id"]]["a_notes_left_out"] + S[p["id"]]["b_notes_left_out"] > 0 for p in P])
    flag = np.array([any(OUTSIDE.search(" ".join(O[k]["events"] + [O[k]["ending"]])) for k in (p["winner_key"], p["loser_key"])) for p in P])
    short = np.array([S[p["id"]]["target"] < 200 for p in P])
    res["controls"]["subsets"] = {}
    for name, use in (("pairs where neither story has a note to readers", ~notes), ("pairs whose outlines do not speak of author, readers or forum", ~flag),
                      ("pairs where both stories have at least 200 words of sentences", ~short), ("pairs within 15% of each other's length", np.abs(logw) <= np.log(1.15))):
        ix = np.flatnonzero(use)
        r = {"n": int(len(ix)),
             "outline-only plot, winner has more (ties as half)": ci(lambda i: ((bp[ix][i] + 1) / 2).mean(), len(ix)),
             "sentences-only language, winner has more (ties as half)": ci(lambda i: ((bl[ix][i] + 1) / 2).mean(), len(ix)),
             "forced choice, outline only": ci(lambda i: hit["outline"][ix][i].mean(), len(ix)),
             "forced choice, sentences only": ci(lambda i: hit["sentences"][ix][i].mean(), len(ix))}
        res["controls"]["subsets"][name] = r
        say(f"{name} ({len(ix)}): outline plot {pct(r['outline-only plot, winner has more (ties as half)'])} | sentences language {pct(r['sentences-only language, winner has more (ties as half)'])} | "
            f"forced choice: outline {pct(r['forced choice, outline only'])}, sentences {pct(r['forced choice, sentences only'])}")
    # order of A and B
    res["controls"]["position"] = {}
    for arm, A, v in (("plot", A_plot, "outline"), ("prose", A_prose, "sentences")):
        Sw = answers(arm, swapped=True)
        for j in JUDGES:
            first = np.mean([A[j][p["id"]]["better"] == "A" for p in P])
            r = {"picks the first-shown story": float(first)}
            ids_sw = [p["id"] for p in P if p["id"] in Sw[j]]
            if ids_sw:
                same = np.mean([(A[j][i]["better"] == "A") != (Sw[j][i]["better"] == "A") for i in ids_sw])       # the same story is picked when A and B are exchanged
                r.update(n_swapped=len(ids_sw), same_story_after_swap=float(same), picks_first_when_swapped=float(np.mean([Sw[j][i]["better"] == "A" for i in ids_sw])))
            res["controls"]["position"][f"{v} only, {j}"] = r
            say(f"{v} only, {j}: picks the first-shown story in {first:.1%}" + (f" | {len(ids_sw)} pairs shown again with A and B exchanged: same story picked in {r['same_story_after_swap']:.1%}, "
                                                                           f"first-shown picked in {r['picks_first_when_swapped']:.1%}" if ids_sw else " | no swapped run"))

    # ---- 7. pairs to read
    with open(f"{OUT}/examples.md", "w") as f:
        f.write("# Pairs to read\n\nOutlines were written by a model from the stories; the stories themselves are not shown. \"Plot\" is the judges' answer from the outlines alone, "
                "\"language\" their answer from sampled sentences alone.\n")
        order = np.random.default_rng(SEED).permutation(n)
        for title, cond in (("Plot (outline only) favours the winner, language (sentences only) favours the loser", (bp == 1) & (bl == -1)),
                            ("Language (sentences only) favours the winner, plot (outline only) favours the loser", (bp == -1) & (bl == 1))):
            f.write(f"\n## {title} ({int(cond.sum())} pairs; four shown)\n")
            for i in [i for i in order if cond[i]][:4]:
                p = P[i]
                f.write(f"\n### {p['id']} — prompt: {' '.join(p['prompt'].split())[:200]}\n")
                for who in ("winner", "loser"):
                    o = O[p[f"{who}_key"]]
                    f.write(f"\n**The {who}** (more upvotes)\n\n" if who == "winner" else f"\n**The {who}**\n\n")
                    f.write("\n".join(f"{k + 1}. {e}" for k, e in enumerate(o["events"])) + f"\n\nEnding: {o['ending']}\n")
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
    open(f"{OUT}/log_analysis.txt", "w").write("\n".join(LINES) + "\n")
    say(f"\nwrote {OUT}/results.json, log_analysis.txt and examples.md")


if __name__ == "__main__":
    main()
