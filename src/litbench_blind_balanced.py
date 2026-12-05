"""Plot or prose? The blind test with both orders of A and B.

Added on 4 December 2026 AFTER the first results of src/litbench_blind_analysis.py were read. The reason: the position
check of that analysis showed a strong effect of the order (one judge picked the second-shown outline in about three of
four pairs). So every pair was shown a second time with A and B exchanged, and here an answer is the two orders together:

  a judge's answer   the story it names in both orders; if the two orders name different stories, no side
  the panel          the sign of the sum over the two judges and the two orders (four answers)
  forced choice      1 if a judge picks the winner in both orders, 0.5 if its pick changes with the order, 0 if it
                     picks the loser in both; then the mean of the two judges

The measures and the parts are those of src/litbench_blind_analysis.py. The full-text answers were given in one order
only, so they are not balanced here.

    PYTHONPATH=src .venv/bin/python -I src/litbench_blind_balanced.py

Writes results/litbench_blind/: balanced.json, log_balanced.txt.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict

import litbench_blind_analysis as ba
import litbench_claims_conflict as cc

OUT, RES, JUDGES, SEED, CODE = ba.OUT, ba.RES, ba.JUDGES, ba.SEED, ba.CODE
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LINES.append(s)


pct, pts = ba.pct, ba.pts


def main():
    rng = np.random.default_rng(SEED)
    items, ids, P, each_full, panel_full, logw, flip = cc.load()
    plot_ids = [x["id"] for x in items if x["kind"] == "plot"]
    plot_names = {x["id"]: x["property"] for x in items if x["kind"] == "plot"}
    lang_id = next(x["id"] for x in items if x["kind"] == "style" and "language" in x["property"])
    A = {(arm, sw): ba.answers(arm, swapped=sw) for arm in ("plot", "prose") for sw in (False, True)}
    keep = np.array([all(p["id"] in A[k][j] for k in A for j in JUDGES) for p in P])
    say(f"{len(P)} pairs with full-text answers; {keep.sum()} have both blind arms in both orders from both judges")
    P = [p for p, k in zip(P, keep) if k]
    panel_full, logw, flip = panel_full[keep], logw[keep], flip[keep]
    n = len(P)
    res = dict(n_pairs=n, note="added after the first blind results were read; every pair in both orders of A and B")
    ci = lambda fn, m=n: cc.ci(fn, m, rng)

    def side(arm, sw, j, k):                 # +1 = the winner
        a = A[arm, sw][j]
        return np.array([CODE[a[p["id"]][k]] * (1 if a[p["id"]]["a_is"] == "winner" else -1) for p in P])

    Q = {"plot": plot_ids + ["better"], "prose": ["language", "writing", "better"]}
    S = {(arm, sw, j): {k: side(arm, sw, j, k) for k in Q[arm]} for arm in Q for sw in (False, True) for j in JUDGES}
    for (arm, sw, j), d in S.items():
        if arm == "plot":
            d["plot"] = np.sign(sum(d[i] for i in plot_ids))

    say("\n== 0. How much does the order of A and B decide? ==")
    res["order"] = {}
    for arm, qs in (("plot", ["better", "plot"]), ("prose", ["better", "language", "writing"])):
        for j in JUDGES:
            for k in qs:
                a, b = S[arm, False, j][k], S[arm, True, j][k]
                use = (a != 0) & (b != 0)
                first = np.mean([A[arm, False][j][p["id"]]["better"] == "A" for p in P] + [A[arm, True][j][p["id"]]["better"] == "A" for p in P]) if k == "better" else None
                r = dict(n=int(use.sum()), same_story_in_both_orders=float((a[use] == b[use]).mean()), picks_first_shown=None if first is None else float(first))
                res["order"][f"{arm} arm, {j}, {k}"] = r
                say(f"{arm} arm, {j}, {k}: names the same story in both orders in {r['same_story_in_both_orders']:.1%} of {use.sum()} pairs"
                    + (f" | picks the first-shown story in {first:.1%} of all showings" if first is not None else ""))

    # ---- balanced measures
    bal = {}
    for arm in Q:
        for k in Q[arm]:
            bal[f"{arm}:{k}"] = np.sign(sum(S[arm, sw, j][k] for sw in (False, True) for j in JUDGES))
    plot_sum = np.column_stack([bal[f"plot:{i}"] for i in plot_ids]).sum(1)
    bp, bl, bw = np.sign(plot_sum), bal["prose:language"], bal["prose:writing"]
    hit = {v: np.mean([((S[arm, False, j]["better"] == 1) * 0.5 + (S[arm, True, j]["better"] == 1) * 0.5) for j in JUDGES], 0) for v, arm in (("outline", "plot"), ("sentences", "prose"))}
    fp = np.sign(panel_full[:, [ids.index(i) for i in plot_ids]].sum(1))
    fl = panel_full[:, ids.index(lang_id)]

    def whm(t):
        use = t != 0
        return dict(picks_a_side=int(use.sum()), no_side=float(1 - use.mean()), among_sides=ci(lambda i: (t[i][t[i] != 0] == 1).mean()), ties_as_half=ci(lambda i: ((t[i] + 1) / 2).mean()))

    say("\n== 1. Is the winner the story with more of it? (both orders together) ==")
    say("(share among pairs where a side is picked | with a pair without a side counted as half | share of pairs without a side)")
    res["winner_has_more"] = {}
    rows = [("plot, the eight together: OUTLINE ONLY", bp), ("clean language: SENTENCES ONLY", bl), ("sentence-level writing: SENTENCES ONLY", bw)]
    rows += [(f"   {plot_names[i]}: OUTLINE ONLY", bal[f"plot:{i}"]) for i in plot_ids]
    rows += [("for comparison, one order only: plot, full text", fp), ("for comparison, one order only: clean language, full text", fl)]
    for name, t in rows:
        r = whm(t)
        res["winner_has_more"][name.strip()] = r
        say(f"{name:<86} {pct(r['among_sides'])} | {pct(r['ties_as_half'])} | no side {r['no_side']:.0%}")
    d = lambda a, b: ci(lambda i: ((a[i] + 1) / 2).mean() - ((b[i] + 1) / 2).mean())
    res["differences_ties_as_half"] = {"sentences-only language minus outline-only plot": d(bl, bp), "sentences-only writing minus outline-only plot": d(bw, bp),
                                       "plot: outline only minus full text": d(bp, fp), "language: sentences only minus full text": d(bl, fl)}
    for k, v in res["differences_ties_as_half"].items():
        say(f"difference, {k}: {pts(v)} points")

    say("\n== 2. The forced choice 'which would more readers prefer and upvote' (both orders together) ==")
    res["forced_choice"] = {}
    for v, arm in (("outline", "plot"), ("sentences", "prose")):
        r = {"mean of the two judges": ci(lambda i: hit[v][i].mean())}
        for j in JUDGES:
            a, b = S[arm, False, j]["better"], S[arm, True, j]["better"]
            r[j] = ci(lambda i, a=a, b=b: ((a[i] == 1) * 0.5 + (b[i] == 1) * 0.5).mean())
            r[j + ", when it names the same story in both orders"] = dict(share_of_pairs=float((a == b).mean()), accuracy=ci(lambda i, a=a, b=b: (a[i][a[i] == b[i]] == 1).mean()))
        res["forced_choice"][f"{v} only"] = r
        say(f"{v} only: mean of the two judges {pct(r['mean of the two judges'])} | " + " | ".join(f"{j} {pct(r[j])}" for j in JUDGES))
        for j in JUDGES:
            x = r[j + ", when it names the same story in both orders"]
            say(f"   {j} names the same story in both orders in {x['share_of_pairs']:.0%} of pairs; it is then the winner in {pct(x['accuracy'])}")
    res["forced_choice"]["sentences minus outline"] = ci(lambda i: (hit["sentences"][i] - hit["outline"][i]).mean())
    say(f"sentences only minus outline only: {pts(res['forced_choice']['sentences minus outline'])} points")
    W = {j: {r["id"]: r for r in map(json.loads, open(f"{RES}/litbench_judge/answers_{j}.jsonl")) if "error" not in r and r.get("set") == "votes"} for j in JUDGES}
    ie = np.flatnonzero([all(p["id"] in W[j] for j in JUDGES) for p in P])
    whole = np.mean([[(1.0 if (W[j][P[i]["id"]]["better"] == "A") == (W[j][P[i]["id"]]["a_is"] == "winner") else 0.0) for i in ie] for j in JUDGES], 0)
    r = {"n": int(len(ie)), "whole story (one order)": ci(lambda i: whole[i].mean(), len(ie)), "outline only": ci(lambda i: hit["outline"][ie][i].mean(), len(ie)),
         "sentences only": ci(lambda i: hit["sentences"][ie][i].mean(), len(ie)),
         "whole minus outline": ci(lambda i: (whole[i] - hit["outline"][ie][i]).mean(), len(ie)), "whole minus sentences": ci(lambda i: (whole[i] - hit["sentences"][ie][i]).mean(), len(ie)),
         "sentences minus outline": ci(lambda i: (hit["sentences"][ie][i] - hit["outline"][ie][i]).mean(), len(ie))}
    res["forced_choice"]["the earlier pairs"] = r
    say(f"the {len(ie)} earlier pairs: whole story (one order) {pct(r['whole story (one order)'])} | outline only {pct(r['outline only'])} | sentences only {pct(r['sentences only'])}")
    say(f"   whole minus outline {pts(r['whole minus outline'])} | whole minus sentences {pts(r['whole minus sentences'])} | sentences minus outline {pts(r['sentences minus outline'])}")

    say("\n== 3. Echo check ==")
    def agree(a, b):
        use = (a != 0) & (b != 0)
        return dict(n=int(use.sum()), same_story=ci(lambda i: (a[i] == b[i])[(a[i] != 0) & (b[i] != 0)].mean()))
    res["agreement"] = {"full-text plot and outline-only plot": agree(fp, bp), "full-text plot and sentences-only language": agree(fp, bl),
                        "full-text language and sentences-only language": agree(fl, bl), "full-text language and outline-only plot": agree(fl, bp),
                        "outline-only plot and sentences-only language": agree(bp, bl), "outline-only plot and sentences-only writing": agree(bp, bw),
                        "full-text plot and full-text language": agree(fp, fl)}
    for k, v in res["agreement"].items():
        say(f"{k}: same story in {pct(v['same_story'])} of {v['n']} pairs")

    def zcols(*cols):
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

    names = ["outline-only plot (sum of 8)", "sentences-only language", "sentences-only writing", "log length of the story", "story probe"]
    res["what_the_full_text_plot_answer_follows"] = coefs(zcols(plot_sum, bl, bw, logw), (fp * flip == 1).astype(int), names[:4], use=fp != 0)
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
    sc = pd.read_csv(f"{RES}/litbench_probe/scores.csv", usecols=["key", "sae_mean"]).set_index("key")
    probe = sc.sae_mean.reindex([p["winner_key"] for p in P]).to_numpy() - sc.sae_mean.reindex([p["loser_key"] for p in P]).to_numpy()
    res["vote_model"] = {}
    for label, cols, nm in (("blind plot and blind language", [plot_sum, bl], names[:2]), ("blind plot, language, writing", [plot_sum, bl, bw], names[:3]),
                            ("with story length and the story probe", [plot_sum, bl, bw, logw, probe], names)):
        res["vote_model"][label] = coefs(zcols(*cols), y, nm)
        say(f"model with {label} (per standard deviation):")
        for k, v in res["vote_model"][label].items():
            say(f"   {k}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]")
    res["held_out"], hits = {}, {}
    sets = {"story probe alone": [probe], "probe + outline plot": [probe, plot_sum], "probe + sentences language + writing": [probe, bl, bw],
            "probe + outline plot + sentences language + writing": [probe, plot_sum, bl, bw], "outline plot alone": [plot_sum],
            "sentences language + writing alone": [bl, bw], "outline plot + sentences language + writing, no probe": [plot_sum, bl, bw]}
    for label, cols in sets.items():
        pred = cross_val_predict(LogisticRegression(max_iter=3000), zcols(*cols), y, cv=KFold(5, shuffle=True, random_state=SEED))
        hits[label] = (pred == y).astype(float)
        res["held_out"][label] = ci(lambda i, h=hits[label]: h[i].mean())
        say(f"held-out accuracy (5 folds), {label}: {pct(res['held_out'][label])}")
    for label in list(sets)[1:4]:
        dd = hits[label] - hits["story probe alone"]
        res["held_out"][label + " minus probe alone"] = ci(lambda i, dd=dd: dd[i].mean())
        say(f"   {label} minus probe alone: {pts(res['held_out'][label + ' minus probe alone'])} points")

    say("\n== 6. Pairs close in length ==")
    ix = np.flatnonzero(np.abs(logw) <= np.log(1.15))
    r = {"n": int(len(ix)), "outline-only plot (ties as half)": ci(lambda i: ((bp[ix][i] + 1) / 2).mean(), len(ix)), "sentences-only language (ties as half)": ci(lambda i: ((bl[ix][i] + 1) / 2).mean(), len(ix)),
         "sentences-only writing (ties as half)": ci(lambda i: ((bw[ix][i] + 1) / 2).mean(), len(ix)),
         "forced choice, outline": ci(lambda i: hit["outline"][ix][i].mean(), len(ix)), "forced choice, sentences": ci(lambda i: hit["sentences"][ix][i].mean(), len(ix))}
    res["close_in_length"] = r
    say(f"{len(ix)} pairs within 15% of each other's length: " + " | ".join(f"{k} {pct(v)}" for k, v in r.items() if k != "n"))
    for name, t in (("outline-only plot goes to the longer story", bp), ("sentences-only language goes to the longer story", bl), ("sentences-only writing goes to the longer story", bw)):
        use = (t != 0) & (logw != 0)
        res[name] = dict(n=int(use.sum()), share=ci(lambda i: (np.sign(logw[i]) == t[i])[(t[i] != 0) & (logw[i] != 0)].mean()))
        say(f"{name}: {pct(res[name]['share'])} of {use.sum()} pairs")

    json.dump(res, open(f"{OUT}/balanced.json", "w"), indent=1)
    open(f"{OUT}/log_balanced.txt", "w").write("\n".join(LINES) + "\n")
    say(f"\nwrote {OUT}/balanced.json and log_balanced.txt")


if __name__ == "__main__":
    main()
