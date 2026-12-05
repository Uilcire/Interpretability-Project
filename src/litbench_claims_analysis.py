"""Do the names of the probe's strongest features hold on held-out pairs? Analysis of src/litbench_claims.py.

    PYTHONPATH=src .venv/bin/python src/litbench_claims_analysis.py

This file was written before any judge answer was read. For each of the 1,000 held-out test pairs each judge said, for 50
properties, which story has more of it. Answers are turned to the winner's side: +1 the winner (more upvotes) has more,
-1 the loser has more, 0 "same". The panel is the two judges together: their common side, or the side one of them
picks when the other says "same", or 0 when they pick opposite sides.

  quality    how often the two judges give the same answer; and, for the two style properties, how often a judge
             agrees with its own answer to the dedicated question it was asked on 3 December (first 500 pairs)
  features   for each of the 40 named features:
               name fits      among pairs where the panel picks a side, how often that side is the story in which the
                              feature is higher (chance 50%). "Other names" is the same number for the names of the
                              other features with a weight of the same sign: what any name of that group reaches.
               claim          among pairs where the panel picks a side, how often it is the winner. The probe's weight
                              says which way this should go.
  by hand    for the eight plot properties and the two style properties: how often the winner has more; how often the
             story probe prefers the story that has more; and whether the model's averaged activations can predict the
             panel's answer on held-out pairs, from the text as written and from the sentence-shuffled text
             (5-fold cross-validation over the pairs; the same folds for both).
  vote       how well the judged properties alone predict the vote (5-fold cross-validation), next to the story probe
  split      the main counts on the 500 pairs the judges had read before and on the 500 new pairs, separately

Writes results/litbench_claims/: results.json, log.txt, features_table.csv, byhand_table.csv.
"""
import json
import os

import numpy as np
import pandas as pd

from probe_litbench import fit_path

DATA, RES = os.environ.get("CS230_DATA", "data"), os.environ.get("CS230_RESULTS", "results")
OUT = f"{RES}/litbench_claims"
JUDGES, SEED, N_BOOT = ["kimi-k2.5", "glm-5"], 230, 2000
LAMS = np.logspace(2, -2, 9)


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def share_ci(hit, rng):
    """Mean of a 0/1 (or 0/0.5/1) vector with a 95% interval from resampling pairs (one pair per prompt)."""
    hit = np.asarray(hit, float)
    if len(hit) < 20:
        return float("nan"), [float("nan"), float("nan")]
    b = hit[rng.integers(0, len(hit), (N_BOOT, len(hit)))].mean(1)
    return float(hit.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def fmt(v, c):
    return f"{100 * v:5.1f}% [{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def cache_rows(cache, keys):
    at = {k: i for i, k in enumerate(open(f"{DATA}/cache/{cache}/keys.txt").read().split())}
    return np.array([at[k] for k in keys])


def cv_margins(X, c, r, seed):
    """Held-out margins (score of story c minus story r) of a pairwise probe, 5-fold over the pairs."""
    n, m = len(c), np.zeros(len(c))
    fold = np.random.default_rng(seed).permutation(n) % 5
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        p = np.random.default_rng(seed + 1 + k).permutation(tr)
        va, ft = p[:max(len(tr) // 6, 10)], p[max(len(tr) // 6, 10):]
        rows = np.union1d(c[ft], r[ft])
        mu, sd = X[rows].mean(0), X[rows].std(0)
        sd[sd < 1e-6] = 1.0
        Z = ((X - mu) / sd).astype(np.float32)
        w, _, _ = fit_path(Z, (c[ft], r[ft]), (c[va], r[va]), LAMS)
        s = Z @ w.astype(np.float32)
        m[te] = s[c[te]] - s[r[te]]
    return m


def main():
    open(f"{OUT}/log.txt", "w").close()
    rng = np.random.default_rng(SEED)
    items = json.load(open(f"{OUT}/items.json"))
    ids = [x["id"] for x in items]
    P = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k not in ("a", "b", "prompt")} for l in open(f"{OUT}/pairs.jsonl")])
    ans = {}
    for j in JUDGES:
        A = {r["id"]: r for r in map(json.loads, open(f"{OUT}/answers_{j}.jsonl")) if "error" not in r}
        assert len({r["list"] for r in A.values()}) == 1, "a judge answered more than one version of the list"
        ans[j] = A
    P = P[P.id.isin(set.intersection(*[set(a) for a in ans.values()]))].reset_index(drop=True)
    n, a_win = len(P), (P.a_is == "winner").to_numpy()
    say(f"pairs answered by both judges: {n} of 1000 | judged before: {int(P.judged_before.sum())}, new: {int((~P.judged_before).sum())} | A is the winner in {a_win.mean():.1%}")

    # ---- answers: AB[j] is +1 for A, -1 for B, 0 for same; T is the same turned to the winner's side
    code = {"A": 1, "B": -1, "same": 0}
    AB = {j: np.array([[code[ans[j][i][p]] for p in ids] for i in P.id]) for j in JUDGES}
    flip = np.where(a_win, 1, -1)[:, None]
    T = {j: AB[j] * flip for j in JUDGES}
    panel_ab = np.sign(AB[JUDGES[0]] + AB[JUDGES[1]])
    panel = panel_ab * flip
    res = {"pairs": n, "judges": JUDGES, "items": len(ids), "quality": {}, "features": {}, "by_hand": {}}

    # ---- quality of the answers
    same_ans = (AB[JUDGES[0]] == AB[JUDGES[1]]).mean()
    both = (AB[JUDGES[0]] != 0) & (AB[JUDGES[1]] != 0)
    same_side = (AB[JUDGES[0]] == AB[JUDGES[1]])[both].mean()
    res["quality"] = {"identical_answers": float(same_ans), "same_side_when_both_pick_one": float(same_side), "both_pick_a_side": float(both.mean()),
                      "answer_same": {j: float((AB[j] == 0).mean()) for j in JUDGES}, "answer_A": {j: float((AB[j] == 1).mean()) for j in JUDGES},
                      "panel_picks_a_side": float((panel != 0).mean())}
    say(f"the two judges give the identical answer in {same_ans:.1%} of all answers; both pick a side in {both.mean():.1%}, and then the same side in {same_side:.1%}")
    say("share of answers that are 'same': " + ", ".join(f"{j} {(AB[j] == 0).mean():.1%}" for j in JUDGES) + " | share that are 'A': "
        + ", ".join(f"{j} {(AB[j] == 1).mean():.1%}" for j in JUDGES) + f" | the panel picks a side in {(panel != 0).mean():.1%}")
    old = {j: {r["id"]: r for r in map(json.loads, open(f"{RES}/litbench_judge/answers_{j}.jsonl")) if "error" not in r and r["set"] == "votes"} for j in JUDGES}
    for it, key in [(next(x for x in items if x["property"].startswith("correct, clean language")), "language"), (next(x for x in items if x["property"] == "spoken dialogue"), "dialogue")]:
        col = ids.index(it["id"])
        for j in JUDGES:
            rows = [i for i, pid in enumerate(P.id) if pid in old[j]]
            now, then = AB[j][rows, col], np.array([code[old[j][P.id[i]][key]] for i in rows])
            pick = (now != 0) & (then != 0)
            res["quality"][f"{key}, {j}: same side as its dedicated answer"] = {"n": int(pick.sum()), "share": float((now == then)[pick].mean())}
            say(f"   {key:9s} {j:10s}: same side as its own answer to the dedicated question on {pick.sum()} of the earlier pairs: {(now == then)[pick].mean():.1%}")

    # ---- features
    keep_w = np.load(f"{RES}/litbench_probe/weights_sae_mean.npz")
    wm = np.load(f"{DATA}/cache/litbench/whole_mean.npy", mmap_mode="r")
    rw, rl = cache_rows("litbench", P.winner_key), cache_rows("litbench", P.loser_key)
    F = [x for x in items if x["kind"] == "feature"]
    fcol = {x["feature"]: ids.index(x["id"]) for x in F}
    fids = [x["feature"] for x in F]
    d = np.column_stack([np.asarray(wm[rw][:, f], np.float32) - np.asarray(wm[rl][:, f], np.float32) for f in fids])     # winner minus loser
    sc = pd.read_csv(f"{RES}/litbench_probe/scores.csv", usecols=["key", "sae_mean", "dense"]).set_index("key")
    probe = sc.sae_mean.reindex(P.winner_key).to_numpy() - sc.sae_mean.reindex(P.loser_key).to_numpy()
    acc_probe, ci_probe = share_ci(probe > 0, rng)
    res["story_probe_on_these_pairs"] = {"accuracy": acc_probe, "ci95": ci_probe}
    say(f"\nthe story probe (SAE, trained on the training pairs) on these {n} pairs: {fmt(acc_probe, ci_probe)}")

    def fits(tcol, dcol, mask=None):
        use = (panel[:, tcol] != 0) & (d[:, dcol] != 0)
        if mask is not None:
            use &= mask
        return (np.sign(panel[use, tcol]) == np.sign(d[use, dcol]))

    rows = []
    for k, x in enumerate(F):
        col, sgn = fcol[x["feature"]], np.sign(x["weight"])
        fit_v, fit_c = share_ci(fits(col, k), rng)
        others = [kk for kk, y in enumerate(F) if kk != k and np.sign(y["weight"]) == sgn]
        other = float(np.mean([fits(col, kk).mean() for kk in others]))
        t = panel[:, col]
        cl_v, cl_c = share_ci(t[t != 0] > 0, rng)
        own_v, own_c = share_ci(d[d[:, k] != 0, k] > 0, rng)
        halves = {h: (float(fits(col, k, m).mean()) if fits(col, k, m).size >= 20 else float("nan"), float((t[m & (t != 0)] > 0).mean()) if (m & (t != 0)).sum() >= 20 else float("nan"))
                  for h, m in [("before", P.judged_before.to_numpy()), ("new", ~P.judged_before.to_numpy())]}
        rows.append({"id": x["id"], "feature": x["feature"], "weight": x["weight"], "level": x["level"], "clear": x["clear"], "property": x["property"],
                     "panel_picks_a_side": float((t != 0).mean()), "n_fit": int(fits(col, k).size), "name_fits": fit_v, "fit_lo": fit_c[0], "fit_hi": fit_c[1], "other_names": other,
                     "n_claim": int((t != 0).sum()), "winner_has_more": cl_v, "claim_lo": cl_c[0], "claim_hi": cl_c[1], "feature_higher_in_winner": own_v, "own_lo": own_c[0], "own_hi": own_c[1],
                     "fit_before": halves["before"][0], "fit_new": halves["new"][0], "claim_before": halves["before"][1], "claim_new": halves["new"][1]})
    Ft = pd.DataFrame(rows)
    Ft["name_holds"] = Ft.fit_lo > 0.5
    Ft["claim_as_weight_says"] = np.where(Ft.weight > 0, Ft.claim_lo > 0.5, Ft.claim_hi < 0.5)
    Ft["claim_against_weight"] = np.where(Ft.weight > 0, Ft.claim_hi < 0.5, Ft.claim_lo > 0.5)
    Ft.to_csv(f"{OUT}/features_table.csv", index=False, float_format="%.4g")
    say(f"\n-- the 40 named features (name fits: chance 50%; claim: how often the winner has more, among pairs where the panel picks a side)")
    say(f"{'id':4s} {'feature':>7s} {'weight':>8s} {'level':8s} {'side':>5s} {'name fits':>22s} {'other':>6s} {'winner has more':>22s} {'feature higher in winner':>24s}  property")
    for r in Ft.sort_values("weight", ascending=False).itertuples():
        mark = ("N" if r.name_holds else "-") + ("C" if r.claim_as_weight_says else ("X" if r.claim_against_weight else "-"))
        say(f"{r.id:4s} {r.feature:7d} {r.weight:+8.4f} {r.level:8s} {100 * r.panel_picks_a_side:4.0f}% {fmt(r.name_fits, [r.fit_lo, r.fit_hi]):>22s} {100 * r.other_names:5.1f}% "
            f"{fmt(r.winner_has_more, [r.claim_lo, r.claim_hi]):>22s} {fmt(r.feature_higher_in_winner, [r.own_lo, r.own_hi]):>24s} {mark} {r.property[:70]}")
    summ = {"names_that_hold": int(Ft.name_holds.sum()), "names_that_hold_and_beat_other_names_by_5_points": int((Ft.name_holds & (Ft.name_fits - Ft.other_names > 0.05)).sum()),
            "claims_as_the_weight_says": int(Ft.claim_as_weight_says.sum()), "claims_against_the_weight": int(Ft.claim_against_weight.sum()),
            "name_holds_and_claim_as_weight_says": int((Ft.name_holds & Ft.claim_as_weight_says).sum()), "median_name_fits": float(Ft.name_fits.median()),
            "median_other_names": float(Ft.other_names.median()), "levels": Ft.level.value_counts().to_dict(), "unclear_names": int((~Ft.clear).sum()),
            "fit_before_vs_new_correlation": float(Ft[["fit_before", "fit_new"]].dropna().corr().iloc[0, 1]), "claim_before_vs_new_correlation": float(Ft[["claim_before", "claim_new"]].dropna().corr().iloc[0, 1])}
    res["features"] = {"summary": summ, "table": Ft.to_dict("records")}
    say(f"\nof 40 names: {summ['names_that_hold']} hold (interval above 50%), {summ['names_that_hold_and_beat_other_names_by_5_points']} of them by 5 points or more over the other names of their group "
        f"| median fit {summ['median_name_fits']:.1%}, other names {summ['median_other_names']:.1%}")
    say(f"claims: {summ['claims_as_the_weight_says']} go the way the weight says (interval excludes 50%), {summ['claims_against_the_weight']} go the other way, the rest are not clear "
        f"| both the name holds and the claim goes the weight's way: {summ['name_holds_and_claim_as_weight_says']}")
    say(f"level given by the namer: {summ['levels']} | names marked unclear: {summ['unclear_names']}")
    say(f"the 500 earlier pairs against the 500 new ones, across the 40 features: correlation of name fit {summ['fit_before_vs_new_correlation']:+.2f}, of the claim {summ['claim_before_vs_new_correlation']:+.2f}")

    # ---- properties written by hand
    keys = pd.unique(np.concatenate([P.winner_key, P.loser_key]))
    at = {k: i for i, k in enumerate(keys)}
    iw, il = P.winner_key.map(at).to_numpy(), P.loser_key.map(at).to_numpy()
    keep = keep_w["keep"]
    X = {}
    for text, cache in [("as written", "litbench"), ("shuffled", "litbench_shuffled")]:
        rr = cache_rows(cache, keys)
        o = np.argsort(rr)
        for kind, name in [("dense", "dense"), ("sae", "whole_mean")]:
            arr = np.load(f"{DATA}/cache/{cache}/{name}.npy", mmap_mode="r")
            got = np.asarray(arr[rr[o]], np.float32) if kind == "dense" else np.asarray(arr[rr[o]][:, keep], np.float32)
            X[kind, text] = np.empty_like(got)
            X[kind, text][o] = got

    def predict(tcol_values, label):
        """Can the averaged activations predict which story has more of a property? Held-out accuracy, both text forms."""
        use = np.flatnonzero(tcol_values != 0)
        c = np.where(tcol_values[use] > 0, iw[use], il[use])
        r = np.where(tcol_values[use] > 0, il[use], iw[use])
        out = {"n": int(len(use))}
        for kind in ["dense", "sae"]:
            hit = {text: (cv_margins(X[kind, text], c, r, SEED) > 0).astype(float) for text in ["as written", "shuffled"]}
            for text in hit:
                v, ci = share_ci(hit[text], rng)
                out[f"{kind}, {text}"] = {"accuracy": v, "ci95": ci}
            v, ci = share_ci(hit["shuffled"] - hit["as written"], rng)
            out[f"{kind}, shuffled minus as written"] = {"difference": v, "ci95": ci}
        say(f"   {label[:46]:46s} n {out['n']:4d} | dense: as written {fmt(out['dense, as written']['accuracy'], out['dense, as written']['ci95'])}, shuffled "
            f"{fmt(out['dense, shuffled']['accuracy'], out['dense, shuffled']['ci95'])}, difference {100 * out['dense, shuffled minus as written']['difference']:+.1f} "
            f"[{100 * out['dense, shuffled minus as written']['ci95'][0]:+.1f}, {100 * out['dense, shuffled minus as written']['ci95'][1]:+.1f}] | SAE: "
            f"{100 * out['sae, as written']['accuracy']:.1f}%, {100 * out['sae, shuffled']['accuracy']:.1f}%")
        return out

    H = [x for x in items if x["kind"] != "feature"]
    say(f"\n-- properties written by hand (winner has more: among pairs where the panel picks a side; probe agrees: the story probe prefers the story with more)")
    hrows = []
    for x in sorted(H, key=lambda x: x["kind"]):
        col = ids.index(x["id"])
        t = panel[:, col]
        v, ci = share_ci(t[t != 0] > 0, rng)
        pv, pci = share_ci((np.sign(t) == np.sign(probe))[t != 0], rng)
        hv = {h: float((t[m & (t != 0)] > 0).mean()) for h, m in [("before", P.judged_before.to_numpy()), ("new", ~P.judged_before.to_numpy())]}
        agree = float((T[JUDGES[0]][:, col] == T[JUDGES[1]][:, col])[(T[JUDGES[0]][:, col] != 0) & (T[JUDGES[1]][:, col] != 0)].mean())
        hrows.append({"id": x["id"], "kind": x["kind"], "property": x["property"], "panel_picks_a_side": float((t != 0).mean()), "judges_same_side": agree, "winner_has_more": v, "lo": ci[0], "hi": ci[1],
                      "probe_prefers_the_story_with_more": pv, "probe_lo": pci[0], "probe_hi": pci[1], "winner_has_more_before": hv["before"], "winner_has_more_new": hv["new"]})
        say(f"{x['id']} {x['kind']:5s} side {100 * (t != 0).mean():3.0f}% | judges on the same side {100 * agree:3.0f}% | winner has more {fmt(v, ci)} (earlier pairs {100 * hv['before']:.1f}%, new {100 * hv['new']:.1f}%) "
            f"| probe agrees {fmt(pv, pci)} | {x['property']}")
    Ht = pd.DataFrame(hrows)
    say("\n-- can the model's averaged activations predict the panel's answer? (held-out, 5 folds; 'shuffled' = the same stories with their sentences in random order)")
    pred = {"the vote itself (winner against loser)": predict(np.ones(n), "the vote itself (winner against loser)")}
    for x in sorted(H, key=lambda x: x["kind"]):
        pred[x["property"]] = predict(panel[:, ids.index(x["id"])], f"{x['kind']}: {x['property']}")
    plot_cols = [ids.index(x["id"]) for x in H if x["kind"] == "plot"]
    plot_sum = np.sign(panel[:, plot_cols].sum(1))
    pred["all eight plot properties together (the story with more of them)"] = predict(plot_sum, "plot: the eight together (majority)")
    v, ci = share_ci(plot_sum[plot_sum != 0] > 0, rng)
    say(f"the story with more of the eight plot properties is the winner in {fmt(v, ci)} of the {int((plot_sum != 0).sum())} pairs where one story has more")
    res["by_hand"] = {"table": Ht.to_dict("records"), "predict_from_activations": pred, "more_plot_properties_wins": {"share": v, "ci95": ci, "n": int((plot_sum != 0).sum())}}
    Ht.to_csv(f"{OUT}/byhand_table.csv", index=False, float_format="%.4g")

    # ---- the judged properties alone as a predictor of the vote
    from sklearn.linear_model import LogisticRegressionCV
    y = a_win.astype(int)
    mean_ab = (AB[JUDGES[0]] + AB[JUDGES[1]]) / 2
    fold = np.random.default_rng(SEED).permutation(n) % 5
    say("\n-- the judged properties alone as a predictor of the vote (held-out, 5 folds)")
    res["vote_from_properties"] = {}
    sets = {"the 40 named features": [fcol[f] for f in fids], "the 8 plot properties": plot_cols, "the 2 style properties": [ids.index(x["id"]) for x in H if x["kind"] == "style"], "all 50": list(range(len(ids)))}
    for label, cols in sets.items():
        hit = np.zeros(n)
        for k in range(5):
            tr, te = fold != k, fold == k
            m = LogisticRegressionCV(Cs=6, cv=4, fit_intercept=False, max_iter=2000).fit(mean_ab[tr][:, cols], y[tr])
            hit[te] = (m.predict(mean_ab[te][:, cols]) == y[te])
        v, ci = share_ci(hit, rng)
        res["vote_from_properties"][label] = {"accuracy": v, "ci95": ci}
        say(f"   {label:26s} {fmt(v, ci)}")
    say(f"   {'the story probe':26s} {fmt(acc_probe, ci_probe)}   (trained on the training pairs, not on these)")
    better = {j: {r["id"]: r["better"] for r in old[j].values()} for j in JUDGES}
    rows_b = [i for i, pid in enumerate(P.id) if all(pid in better[j] for j in JUDGES)]
    if rows_b:
        vote = np.array([np.mean([(better[j][P.id[i]] == "A") == a_win[i] for j in JUDGES]) for i in rows_b])
        v, ci = share_ci(vote, rng)
        res["vote_from_properties"]["the judges' own choice of the better story (earlier pairs)"] = {"accuracy": v, "ci95": ci, "n": len(rows_b)}
        say(f"   {'the judges own preference':26s} {fmt(v, ci)}   (their answer to 'which would readers prefer', {len(rows_b)} earlier pairs; a split choice counts as half)")

    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"\nwrote {OUT}/results.json, features_table.csv, byhand_table.csv and log.txt")


if __name__ == "__main__":
    main()
