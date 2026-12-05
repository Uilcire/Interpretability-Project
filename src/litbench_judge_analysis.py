"""What the outside judges said. Reads results/litbench_judge/comparisons.jsonl and every answers_<judge>.jsonl there.

    .venv/bin/python -I src/litbench_judge_analysis.py

A judge saw two texts, A and B, and answered: difference (one sentence), language, events, dialogue (A, B or same) and
better (A or B). This script turns "A/B" back into what the texts were (steered or unsteered, winner or loser, author
or model) and reports, per judge and for the majority of the judges (the "panel"):

  check     answers per set, problems, how often a judge picks A (a judge with no position habit picks A in about half)
  votes     whole stories: how often the judge's choice is the story the readers upvoted more, with the probe's accuracy
            on the same pairs; and whether winners are the ones with more events, cleaner language, more dialogue
  human     the author's own continuation against the model's unsteered continuation
  steer     per kind of push: how often the judge prefers the steered text over the unsteered one (50% = no preference),
            and what it says changed (language, events, dialogue)
  agree     how often two judges make the same choice
  own       does the outside judge agree with the model's own probe? (the probe's change, steered minus unsteered)

All intervals are 95%, from resampling writing prompts. Writes results/litbench_judge/: judge_results.json,
judge_log.txt, judge_steer.csv, differences.md (the judges' one-sentence differences, to read).
"""
import collections
import csv
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SEED, cluster_ci  # noqa: E402

DATA, RES = os.environ.get("CS230_DATA", "data"), os.environ.get("CS230_RESULTS", "results")
OUT, STEER = f"{RES}/litbench_judge", f"{DATA}/steering/litbench_L12_steering"
LOG = f"{OUT}/judge_log.txt"
MIN_ANSWERS = 200                # a judge with fewer readable answers is left out
REF = {"steer": "unsteered", "human": "unsteered", "votes": "loser"}     # the reference side of each set; the other is the "target"
TRAITS = ["language", "events", "dialogue"]


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(LOG, "a").write(msg + "\n")


def rate(groups, x):
    """Mean of x with a 95% interval, resampling prompts. x: 1/0, or NaN to leave out."""
    x, groups = np.asarray(x, float), np.asarray(groups)
    k = ~np.isnan(x)
    if k.sum() == 0:
        return {"share": None, "ci": [None, None], "n": 0}
    lo, hi = cluster_ci(groups[k], lambda i: float(x[k][i].mean()), n_boot=1000)
    return {"share": float(x[k].mean()), "ci": [lo, hi], "n": int(k.sum())}


def fmt(r):
    return "   n/a          " if r["share"] is None else f"{r['share']:6.1%} [{r['ci'][0]:.1%}, {r['ci'][1]:.1%}]"


def main():
    os.makedirs(OUT, exist_ok=True)
    open(LOG, "w").close()
    C = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k not in ("opening", "a", "b", "prompt")} for l in open(f"{OUT}/comparisons.jsonl")]).set_index("id")
    judges, problems = {}, {}
    for p in sorted(glob.glob(f"{OUT}/answers_*.jsonl")):
        name = os.path.basename(p)[len("answers_"):-len(".jsonl")]
        if name == "dryrun":
            continue
        rows = [json.loads(l) for l in open(p)]
        good = {r["id"]: r for r in rows if "error" not in r and r["id"] in C.index}          # the last readable answer of each comparison
        problems[name] = dict(collections.Counter(r["error"] for r in rows if "error" in r and r["id"] not in good))
        if len(good) >= MIN_ANSWERS:
            judges[name] = pd.DataFrame(good.values()).set_index("id")
        else:
            say(f"{name}: {len(good)} readable answers, left out (problems: {problems[name]})")
    assert judges, "no judge has enough answers yet"
    res = {"judges": list(judges), "problems": problems, "comparisons": {s: int(n) for s, n in C.set.value_counts().items()}}

    # ---- every answer as "the target side" (steered / author / winner) = 1, the reference side = 0, same = NaN
    def target(name):
        A = judges[name].reindex(C.index)
        a_is_ref = (C.a_is == C.set.map(REF)).to_numpy()
        out = pd.DataFrame(index=C.index)
        for k in ["better"] + TRAITS:
            v = A[k].to_numpy()
            picks_a = np.where(v == "A", 1.0, np.where(v == "B", 0.0, np.nan))
            out[k] = np.where(a_is_ref, 1 - picks_a, picks_a)                 # NaN stays NaN
            out[k + "_same"] = np.where(pd.isna(v), np.nan, (v == "same").astype(float))
        out["picks_a"] = np.where(A.better.to_numpy() == "A", 1.0, np.where(A.better.to_numpy() == "B", 0.0, np.nan))
        return out

    T = {n: target(n) for n in judges}
    if len(judges) >= 2:                                                      # the panel: what most judges chose; ties and gaps left out
        P = pd.DataFrame(index=C.index)
        for k in ["better"] + TRAITS:
            M = np.column_stack([T[n][k].to_numpy() for n in judges])
            votes, n = np.nansum(M, 1), (~np.isnan(M)).sum(1)
            P[k] = np.where((n >= 2) & (votes * 2 != n), (votes * 2 > n).astype(float), np.nan)
            P[k + "_same"] = np.nan
        P["picks_a"] = np.nan
        T["panel"] = P
    names = list(T)
    g = C.group.to_numpy()

    # ---- check
    say("== check ==")
    res["check"] = {}
    for n in judges:
        cov = {s: int(T[n].better[(C.set == s).to_numpy()].notna().sum()) for s in REF}
        pa = {s: float(np.nanmean(T[n].picks_a[(C.set == s).to_numpy()])) for s in REF}
        res["check"][n] = {"answered": cov, "share_choosing_A": pa, "problems_left": problems[n]}
        say(f"{n:<18} answered {cov} of {res['comparisons']} | chooses A: " + ", ".join(f"{s} {v:.1%}" for s, v in pa.items()) + f" | problems left: {problems[n] or 'none'}")

    # ---- votes: agreement with the readers
    say("\n== whole stories: how often the choice is the story the readers upvoted more ==")
    V = (C.set == "votes").to_numpy()
    pk = pd.read_csv(f"{DATA}/features/litbench_L12_16k_slices/pairs_keys.csv").set_index("row")
    rows = C.key[V].astype(int).to_numpy()
    first = np.arange(V.sum()) < 100                                          # the pairs of the steering openings come first in the file
    res["votes"] = {}
    for n in names:
        x = T[n].better[V].to_numpy()
        r = {"all": rate(g[V], x), "pairs_of_the_steering_openings": rate(g[V][first], x[first]), "other_pairs": rate(g[V][~first], x[~first])}
        for k in TRAITS:
            r[f"winner_has_more_{k}"] = rate(g[V], T[n][k][V].to_numpy())
            r[f"{k}_same"] = float(np.nanmean(T[n][k + "_same"][V])) if n != "panel" else None
        res["votes"][n] = r
        say(f"{n:<18} {fmt(r['all'])} of {r['all']['n']} | steering-opening pairs {fmt(r['pairs_of_the_steering_openings'])} | other pairs {fmt(r['other_pairs'])}")
    sc = pd.read_csv(f"{RES}/litbench_probe/scores.csv", usecols=["key", "dense", "sae_mean", "length"]).set_index("key")
    res["votes"]["probe_on_the_same_pairs"] = {}
    for col in ["sae_mean", "dense", "length"]:
        d = sc[col].reindex(pk.chosen_key.reindex(rows)).to_numpy() - sc[col].reindex(pk.rejected_key.reindex(rows)).to_numpy()
        r = rate(g[V], np.where(np.isnan(d), np.nan, (d > 0).astype(float)))
        res["votes"]["probe_on_the_same_pairs"][col] = r
        say(f"{'our ' + col + ' score':<18} {fmt(r)} of {r['n']} (the probe's weights never saw these test pairs)")
    say("is the winner the story with more of it? (pairs where the judge said 'same' are left out)")
    for n in names:
        r = res["votes"][n]
        say(f"{n:<18} " + " | ".join(f"{k}: winner {fmt(r[f'winner_has_more_{k}'])}" + (f", same {r[f'{k}_same']:.0%}" if r[f"{k}_same"] is not None else "") for k in TRAITS))

    # ---- human: the author against the model
    say("\n== the author's own continuation against the model's unsteered one: how often the author's is preferred ==")
    H = (C.set == "human").to_numpy()
    res["human"] = {}
    for n in names:
        x = T[n].better[H].to_numpy()
        role = C.role[H].to_numpy()
        r = {"all": rate(g[H], x), "winners": rate(g[H][role == "winner"], x[role == "winner"]), "losers": rate(g[H][role == "loser"], x[role == "loser"])}
        r.update({f"author_has_more_{k}": rate(g[H], T[n][k][H].to_numpy()) for k in TRAITS})
        res["human"][n] = r
        say(f"{n:<18} {fmt(r['all'])} | winners' stories {fmt(r['winners'])} | losers' stories {fmt(r['losers'])} | author has cleaner language "
            f"{fmt(r['author_has_more_language'])}, more events {fmt(r['author_has_more_events'])}")

    # ---- steer: per kind of push
    S = (C.set == "steer").to_numpy()
    conds = list(dict.fromkeys(zip(C.direction[S], C.scale[S])))
    conds.sort(key=lambda dc: (["mean_difference", "probe", "random 1", "theme: Language errors", "theme: Dialogue scenes", "theme: Stakes and turns", "prompt_good"].index(dc[0]), dc[1]))
    table, res["steer"] = [], {}
    for d, c in conds:
        m = S & (C.direction == d).to_numpy() & (C.scale == c).to_numpy()
        row = {"direction": d, "scale": c}
        for n in names:
            r = rate(g[m], T[n].better[m].to_numpy())
            row.update({f"{n}": r["share"], f"{n}_lo": r["ci"][0], f"{n}_hi": r["ci"][1], f"{n}_n": r["n"]})
            for k in TRAITS:
                t = rate(g[m], T[n][k][m].to_numpy())
                row[f"{n}_{k}"] = t["share"]
                row[f"{n}_{k}_n"] = t["n"]
        table.append(row)
    ST = pd.DataFrame(table)
    ST.to_csv(f"{OUT}/judge_steer.csv", index=False)
    res["steer"] = table
    say("\n== steered against unsteered, same opening: how often the STEERED text is preferred (50% = no preference) ==")
    say(f"{'push':<34}" + "".join(f"{n[:22]:>26}" for n in names))
    for r in table:
        say(f"{r['direction'] + f' {r['scale']:+g}':<34}" + "".join(
            f"{'n/a':>26}" if r[n] is None else f"{r[n]:>9.1%} [{r[n + '_lo']:.0%}, {r[n + '_hi']:.0%}]".rjust(26) for n in names))
    for k, title in [("language", "cleaner language"), ("events", "more happening"), ("dialogue", "more dialogue")]:
        say(f"\n-- which text has {title}: share saying the STEERED one, among answers that were not 'same' --")
        say(f"{'push':<34}" + "".join(f"{n[:22]:>16}" for n in names))
        for r in table:
            say(f"{r['direction'] + f' {r['scale']:+g}':<34}" + "".join(f"{'n/a':>16}" if r[f'{n}_{k}'] is None else f"{r[f'{n}_{k}']:>16.1%}" for n in names))

    # ---- agreement between judges
    if len(judges) >= 2:
        say("\n== how often two judges make the same choice of the better text ==")
        res["agree"] = {}
        for a, b in itertools.combinations(judges, 2):
            out = {}
            for s in REF:
                m = (C.set == s).to_numpy()
                x, y = T[a].better[m].to_numpy(), T[b].better[m].to_numpy()
                k = ~np.isnan(x) & ~np.isnan(y)
                out[s] = float((x[k] == y[k]).mean()) if k.any() else None
            res["agree"][f"{a} / {b}"] = out
            say(f"{a} / {b}: " + ", ".join(f"{s} {v:.1%}" for s, v in out.items() if v is not None))

    # ---- the outside judges against the model's own probe
    files = sorted(glob.glob(f"{STEER}/texts_*.csv"))
    if files:
        csv.field_size_limit(10 ** 9)
        A = pd.concat([pd.read_csv(p, keep_default_na=False, dtype={"key": str}, usecols=["key", "direction", "scale", "probe_new", "cue_review"]) for p in files], ignore_index=True)
        base = A[A.direction == "none"].drop_duplicates("key").set_index("key")
        AX = A.drop_duplicates(["key", "direction", "scale"]).set_index(["key", "direction", "scale"])
        idx = list(zip(C.key[S], C.direction[S], C.scale[S].astype(float)))
        res["own"] = {}
        say("\n== does the outside judge prefer the text that the model's own probe scores higher? (steered against unsteered) ==")
        for col in ["probe_new", "cue_review"]:
            d = AX[col].reindex(idx).to_numpy(float) - base[col].reindex(C.key[S]).to_numpy(float)
            for n in names:
                x = T[n].better[S].to_numpy()
                k = ~np.isnan(x) & ~np.isnan(d)
                same = ((d[k] > 0) == (x[k] == 1)).astype(float)
                r = rate(g[S][k], same)
                big = np.abs(d[k]) >= np.quantile(np.abs(d[k]), 0.75)
                r["when_the_probe_change_is_large"] = float(same[big].mean())
                res["own"][f"{col} / {n}"] = r
                say(f"{col:<11} {n:<18} same side in {fmt(r)} of {r['n']} | in the quarter with the largest probe change: {r['when_the_probe_change_is_large']:.1%}")

    # ---- the judges' own words
    rng = np.random.default_rng(SEED)
    with open(f"{OUT}/differences.md", "w") as f:
        f.write("# What the judges said is the main difference\n\nEach line: which text the judge preferred, then its sentence. "
                "In the sentence, A and B are the judge's labels; the note in brackets says which one was the steered text.\n")
        for d, c in conds:
            m = np.flatnonzero(S & (C.direction == d).to_numpy() & (C.scale == c).to_numpy())
            f.write(f"\n## {d} {c:+g}\n")
            for n in judges:
                pick = rng.choice(m, min(8, len(m)), replace=False)
                f.write(f"\n**{n}**\n\n")
                for i in pick:
                    cid = C.index[i]
                    if cid in judges[n].index:
                        a = judges[n].loc[cid]
                        steered = "B" if C.a_is.iloc[i] == "unsteered" else "A"
                        f.write(f"- prefers {'steered' if a.better == steered else 'unsteered'} [{steered} = steered]: {a.difference}\n")
    json.dump(res, open(f"{OUT}/judge_results.json", "w"), indent=1, default=float)
    say(f"\nwrote {OUT}/judge_results.json, judge_log.txt, judge_steer.csv, differences.md")


if __name__ == "__main__":
    main()
