"""Plot against language, head to head, in the judges' answers.

A follow-up check, written on 4 December 2026 after the results of litbench_claims_analysis.py were read.
Question: when the judges say one story has the better plot and the other has the cleaner language, which one won the vote?

Usage:
    PYTHONPATH=src .venv/bin/python src/litbench_claims_conflict.py

Reads results/litbench_claims/{items.json, pairs.jsonl, answers_*.jsonl}; writes conflict.json and log_conflict.txt there.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict

OUT = "results/litbench_claims"
JUDGES = ["kimi-k2.5", "glm-5"]
SEED = 0
N_BOOT = 2000
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LINES.append(s)


def ci(fn, n, rng):
    """Value on all pairs, and a 95% interval from resampling pairs."""
    v = fn(np.arange(n))
    b = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    b = [x for x in b if x is not None and not np.isnan(x)]
    return [float(v), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def pct(c):
    return f"{100 * c[0]:.1f}% [{100 * c[1]:.1f}, {100 * c[2]:.1f}]"


def load():
    items = json.load(open(f"{OUT}/items.json"))
    ids = [x["id"] for x in items]
    P = [json.loads(l) for l in open(f"{OUT}/pairs.jsonl")]
    ans = {j: {r["id"]: r for r in map(json.loads, open(f"{OUT}/answers_{j}.jsonl")) if "error" not in r} for j in JUDGES}
    P = [p for p in P if all(p["id"] in ans[j] for j in JUDGES)]
    code = {"A": 1, "B": -1, "same": 0}
    flip = np.array([1 if p["a_is"] == "winner" else -1 for p in P])[:, None]
    each = {j: np.array([[code[ans[j][p["id"]][q]] for q in ids] for p in P]) * flip for j in JUDGES}   # +1: the winner has more
    panel = np.sign(sum(each.values()))
    wa = np.array([len(p["a"].split()) for p in P], float)
    wb = np.array([len(p["b"].split()) for p in P], float)
    a_wins = flip[:, 0] == 1
    logw = np.where(a_wins, np.log(wa / wb), np.log(wb / wa))                                         # winner minus loser, log words
    return items, ids, P, each, panel, logw, flip[:, 0]


def conflict(plot, lang, keep, rng):
    """Among pairs where plot and language point to different stories: share where the winner is the one with the cleaner language."""
    use = keep & (plot * lang == -1)
    hit = (lang[use] == 1).astype(float)
    return int(use.sum()), ci(lambda i: hit[i].mean(), len(hit), rng) if use.sum() >= 20 else None


def main():
    rng = np.random.default_rng(SEED)
    items, ids, P, each, panel, logw, flip = load()
    n = len(P)
    kinds = sorted({x["kind"] for x in items})
    say(f"{n} pairs judged by both; kinds of property: {kinds}")
    plot_ids = [x["id"] for x in items if x["kind"] == "plot"]
    style = [x for x in items if x["kind"] not in ("plot", "feature")]
    say("style properties:", [(x["id"], x["property"]) for x in style])
    lang_id = next(x["id"] for x in style if "language" in x["property"])
    dial_id = next(x["id"] for x in style if "dialogue" in x["property"])
    res = dict(n_pairs=n, note="follow-up check made after the results were read")

    def cols(M):
        psum = M[:, [ids.index(i) for i in plot_ids]].sum(1)
        return psum, np.sign(psum), M[:, ids.index(lang_id)], M[:, ids.index(dial_id)]

    psum, plot, lang, dial = cols(panel)
    everyone = np.ones(n, bool)
    close = np.abs(logw) <= np.log(1.15)

    say("\n== 1. How often do the plot answer and the language answer point to the same story? ==")
    both = (plot != 0) & (lang != 0)
    same = (plot[both] == lang[both]).astype(float)
    res["same_story"] = dict(n=int(both.sum()), share=ci(lambda i: same[i].mean(), len(same), rng))
    say(f"pairs where the panel picks a side on both: {both.sum()}; same story on both: {pct(res['same_story']['share'])}")
    tab = {f"plot {a}, language {b}": int(((plot == x) & (lang == y)).sum())
           for a, x in (("winner", 1), ("tie", 0), ("loser", -1)) for b, y in (("winner", 1), ("tie", 0), ("loser", -1))}
    res["table"] = tab
    for k, v in tab.items():
        say(f"  {k}: {v}")

    say("\n== 2. When they point to different stories, who won the vote? (share: the story with the cleaner language) ==")
    res["conflict"] = {}
    for name, keep in (("all pairs", everyone), ("pairs within 15% in length", close)):
        k, c = conflict(plot, lang, keep, rng)
        res["conflict"][name] = dict(n=k, language_side_wins=c)
        say(f"{name}: {k} conflicting pairs; the cleaner-language story won in {pct(c) if c else 'too few'}")
    strong = np.abs(psum) >= 4
    k, c = conflict(plot, lang, strong, rng)
    res["conflict"]["plot lead of 4 or more of the 8 properties"] = dict(n=k, language_side_wins=c)
    say(f"plot lead of 4 or more of the 8 properties: {k} conflicting pairs; the cleaner-language story won in {pct(c) if c else 'too few'}")
    for j in JUDGES:
        _, pj, lj, _ = cols(each[j])
        k, c = conflict(pj, lj, everyone, rng)
        res["conflict"][f"judge {j} alone"] = dict(n=k, language_side_wins=c)
        say(f"judge {j} alone: {k} conflicting pairs; the cleaner-language story won in {pct(c) if c else 'too few'}")
    res["conflict_by_property"] = {}
    for x in items:
        if x["kind"] != "plot":
            continue
        t = panel[:, ids.index(x["id"])]
        k, c = conflict(t, lang, everyone, rng)
        res["conflict_by_property"][x["property"]] = dict(n=k, language_side_wins=c)
        say(f"  {x['property']}: {k} conflicting pairs; language side won in {pct(c) if c else 'too few'}")

    say("\n== 3. When one is tied, does the other still go with the vote? ==")
    res["one_tied"] = {}
    for name, t, other in (("language, among pairs with plot tied", lang, plot), ("plot, among pairs with language tied", plot, lang)):
        use = (other == 0) & (t != 0)
        hit = (t[use] == 1).astype(float)
        c = ci(lambda i: hit[i].mean(), len(hit), rng) if use.sum() >= 20 else None
        res["one_tied"][name] = dict(n=int(use.sum()), winner_has_more=c)
        say(f"{name}: {use.sum()} pairs; the winner has more in {pct(c) if c else 'too few'}")

    say("\n== 4. One model of the vote with plot, language, dialogue and length together ==")
    # Pairs are oriented as the judges saw them (A, B; the order was fixed by a hash), so the outcome is 'A won'.
    y = (flip == 1).astype(int)
    raw = np.column_stack([psum, lang, dial, logw]) * flip[:, None]
    names = ["plot (sum of the 8 answers)", "clean language", "spoken dialogue", "log length"]
    Z = (raw - raw.mean(0)) / raw.std(0)

    def coef(i, cols_):
        if len(set(y[i])) < 2:
            return None
        m = LogisticRegression(C=1e6, max_iter=2000).fit(Z[i][:, cols_], y[i])
        return m.coef_[0]

    res["joint"] = {}
    for label, cols_ in (("plot and language", [0, 1]), ("plot, language, dialogue", [0, 1, 2]), ("plot, language, dialogue, length", [0, 1, 2, 3])):
        full = coef(np.arange(n), cols_)
        boot = np.array([c for c in (coef(rng.integers(0, n, n), cols_) for _ in range(1000)) if c is not None])
        res["joint"][label] = {}
        say(f"model with {label} (per standard deviation):")
        for k, cidx in enumerate(cols_):
            lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
            res["joint"][label][names[cidx]] = [float(full[k]), float(lo), float(hi)]
            say(f"  {names[cidx]}: {full[k]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        d = boot[:, 0] - boot[:, 1]
        res["joint"][label]["plot minus clean language"] = [float(full[0] - full[1]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        say(f"  plot minus clean language: {full[0] - full[1]:+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")

    say("\n== 5. Do the judges' plot and language answers add to the story probe? ==")
    # The story probe was trained on the training pairs; these 1,000 pairs are test pairs.
    sc = pd.read_csv("results/litbench_probe/scores.csv", usecols=["key", "sae_mean", "dense"]).set_index("key")
    res["with_probe"] = {}
    for pname in ("sae_mean", "dense"):
        pm = (sc[pname].reindex([p["winner_key"] for p in P]).to_numpy() - sc[pname].reindex([p["loser_key"] for p in P]).to_numpy())
        assert not np.isnan(pm).any()
        F = np.column_stack([pm, psum, lang, dial, logw]) * flip[:, None]
        F = (F - F.mean(0)) / F.std(0)
        fn = ["probe score", "plot (sum of the 8 answers)", "clean language", "spoken dialogue", "log length"]
        out = {}
        say(f"-- probe: {pname}")
        hits = {}
        for label, cs in (("probe alone", [0]), ("probe + plot", [0, 1]), ("probe + language", [0, 2]), ("probe + plot + language", [0, 1, 2]),
                          ("plot + language, no probe", [1, 2])):
            pred = cross_val_predict(LogisticRegression(max_iter=2000), F[:, cs], y, cv=KFold(5, shuffle=True, random_state=SEED))
            hits[label] = (pred == y).astype(float)
            out[label] = ci(lambda i, h=hits[label]: h[i].mean(), n, rng)
            say(f"  held-out accuracy, {label}: {pct(out[label])}")
        for label in ("probe + plot", "probe + language", "probe + plot + language"):
            d = hits[label] - hits["probe alone"]
            out[label + " minus probe alone"] = ci(lambda i, d=d: d[i].mean(), n, rng)
            c = out[label + " minus probe alone"]
            say(f"  {label} minus probe alone: {100 * c[0]:+.1f} [{100 * c[1]:+.1f}, {100 * c[2]:+.1f}] points")
        cs = [0, 1, 2]
        full = LogisticRegression(C=1e6, max_iter=2000).fit(F[:, cs], y).coef_[0]
        boot = []
        for _ in range(1000):
            i = rng.integers(0, n, n)
            if len(set(y[i])) == 2:
                boot.append(LogisticRegression(C=1e6, max_iter=2000).fit(F[i][:, cs], y[i]).coef_[0])
        boot = np.array(boot)
        say("  one model with all three (per standard deviation):")
        for k, cidx in enumerate(cs):
            lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
            out["coef " + fn[cidx]] = [float(full[k]), float(lo), float(hi)]
            say(f"    {fn[cidx]}: {full[k]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        res["with_probe"][pname] = out

    json.dump(res, open(f"{OUT}/conflict.json", "w"), indent=1)
    open(f"{OUT}/log_conflict.txt", "w").write("\n".join(LINES) + "\n")
    say(f"\nwrote {OUT}/conflict.json")


if __name__ == "__main__":
    main()
