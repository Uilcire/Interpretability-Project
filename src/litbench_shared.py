"""Do plot and votes use the same activations? Two follow-up tests, written 2026-12-03 late evening AFTER the order
run's results and the same-pairs late-novelty test were read. They are exploratory. The plan below was fixed before
the first run of this file; every number it names is reported whatever it shows.

    PYTHONPATH=src .venv/bin/python src/litbench_shared.py [order] [erase]

Targets (the claims run's judged pairs, results/litbench_claims/, answered by both judges):
  vote         the upvote winner (every judged pair)
  plot         panel answers for: tension that builds (p23), a clear turning point (p35), the eight plot questions
               together (sign of the sum)
  style        panel answers for: clean language (p31), spoken dialogue (p38); a contrast that the vote is known to use
  For a plot or style target, only the pairs where the two-judge panel picks a side. "Same pairs": the vote is scored on
  exactly those pairs too, with the same folds.

order   Does reading the 20 parts of a story in order help predict a target, and more for plot than for the vote?
        Inputs from the layer-12 activation in 20 equal parts (data/cache/litbench_order/win.npy), centred on the
        training stories' mean part and projected on K principal directions fitted on the training stories' parts.
        K = 16 is the main setting (320 inputs in order); K = 64 is also reported.
          mean   token-weighted mean of the parts (K inputs)
          order  the 20 parts in order (20 K inputs)
          bag    the same 20 parts in a random order per story, fixed once (20 K inputs; same size, no order)
        Probes: the claims run's pairwise probe, held-out margins from 5 folds over the pairs (cv_margins).
        Main number, per plot/style target: (order minus bag) for the target minus (order minus bag) for the vote on the
        same pairs, in accuracy points; also order minus mean. Intervals resample prompts (2,000 draws).

erase   Do plot answers survive removing the vote's directions from the averaged activation, and the reverse?
        Inputs: the dense story mean (2,304), standardised on the training stories.
        A. Vote directions removed: repeat 20 times: fit the pairwise vote probe on the 17,123 training pairs (strength
           chosen on validation pairs), record its test accuracy, remove its direction from every story. Then predict each
           plot/style target on the judged pairs (5 folds) after 0, 1, 5, 10 and 20 removed directions. Control: the same
           numbers of random directions removed. Reported: accuracy, and the drop from 0 removed, against the random drop.
        B. Plot directions removed: the same loop with the panel's "eight together" answer as the target (fitted on the
           judged pairs: five sixths to fit, one sixth to choose the strength), 10 rounds. Then refit the vote probe on the
           training pairs and test it on the test pairs, against 10 random directions removed.
        Read with care: the plot directions come from about 850 pairs, so they are noisier than the vote directions;
        removing a direction blocks a linear readout along it, not every way the information could be stored.

Writes results/litbench_shared/: order.json, erase.json, log_order.txt, log_erase.txt.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import litbench_claims_analysis as ca
import litbench_order_analysis as oa
from litbench_story_level import rows_of
from probe_litbench import DATA, LAMS, RES, acc, fit_path

OUT = f"{RES}/litbench_shared"
SEED, N_WIN, HIDDEN = 230, 20, 2304
PLOT = {"p23": "tension that builds", "p35": "a clear turning point", "eight": "the eight plot questions together"}
STYLE = {"p31": "clean language", "p38": "spoken dialogue"}
LOG = [None]


def say(s=""):
    print(s, flush=True)
    with open(LOG[0], "a") as f:
        f.write(s + "\n")


def judged(data):
    """For each target, the judged pairs as (c picked, r other) in the order run's story rows, plus prompt groups."""
    at = {k: i for i, k in enumerate(data.keys)}
    items = json.load(open(f"{oa.CLAIMS}/items.json"))
    ids = [x["id"] for x in items]
    P = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k not in ("a", "b", "prompt")} for l in open(f"{oa.CLAIMS}/pairs.jsonl")])
    ans = {j: {r["id"]: r for r in map(json.loads, open(f"{oa.CLAIMS}/answers_{j}.jsonl")) if "error" not in r} for j in oa.JUDGES}
    P = P[P.id.isin(set.intersection(*[set(a) for a in ans.values()]))].reset_index(drop=True)
    code = {"A": 1, "B": -1, "same": 0}
    flip = np.where((P.a_is == "winner").to_numpy(), 1, -1)[:, None]
    panel = np.sign(sum(np.array([[code[ans[j][i][p]] for p in ids] for i in P.id]) for j in oa.JUDGES)) * flip   # +1: winner has more
    plot_ids = [x["id"] for x in items if x["kind"] == "plot"]
    cols = {i: panel[:, ids.index(i)] for i in list(PLOT)[:2] + list(STYLE)}
    cols["eight"] = np.sign(panel[:, [ids.index(i) for i in plot_ids]].sum(1))
    iw, il, g = P.winner_key.map(at).to_numpy(), P.loser_key.map(at).to_numpy(), P.group.to_numpy()
    T = {"vote": dict(c=iw, r=il, g=g, w=iw, l=il)}
    for k, t in cols.items():
        u = t != 0
        T[k] = dict(c=np.where(t > 0, iw, il)[u], r=np.where(t > 0, il, iw)[u], g=g[u], w=iw[u], l=il[u])
    return T


def group_ci(v, g, n=2000):
    v, g = np.asarray(v, float), np.asarray(g)
    uniq, inv = np.unique(g, return_inverse=True)
    sums, cnt = np.bincount(inv, v, len(uniq)), np.bincount(inv, None, len(uniq))
    rng = np.random.default_rng(SEED)
    b = [(lambda i: sums[i].sum() / cnt[i].sum())(rng.integers(0, len(uniq), len(uniq))) for _ in range(n)]
    return float(v.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def name(k):
    return {**PLOT, **STYLE, "vote": "the vote"}[k]


# ---------------------------------------------------------------- order

def part_order(data, T):
    LOG[0] = f"{OUT}/log_order.txt"
    open(LOG[0], "w").close()
    say("======== order (exploratory): does reading the 20 parts in order help predict plot more than the vote?")
    run, win = data.run, data.open("win")
    tr = np.sort(run.tr_rows)
    t0 = time.time()
    s1, s2, n = np.zeros(HIDDEN), np.zeros((HIDDEN, HIDDEN)), 0
    for i in range(0, len(tr), 512):
        A = np.asarray(win[tr[i:i + 512]], np.float64).reshape(-1, HIDDEN)
        s1 += A.sum(0); s2 += A.T @ A; n += len(A)
    mu = s1 / n
    ev, evec = np.linalg.eigh(s2 / n - np.outer(mu, mu))
    evec, ev = evec[:, ::-1], ev[::-1]
    say(f"principal directions from {n:,} parts of {len(tr):,} training stories ({time.time() - t0:.0f}s)")
    st = np.unique(np.concatenate([np.concatenate([t["c"], t["r"]]) for t in T.values()]))
    loc = np.full(data.M, -1)
    loc[st] = np.arange(len(st))
    W = np.asarray(win[st], np.float32) - mu.astype(np.float32)
    n_tok = data.meta["n_tokens"].astype(np.int64)[st]
    bnd = np.stack([(np.arange(N_WIN + 1) * m) // N_WIN for m in n_tok])
    wt = (np.diff(bnd, axis=1) / n_tok[:, None]).astype(np.float32)
    rng = np.random.default_rng(SEED + 7)
    perm = np.stack([rng.permutation(N_WIN) for _ in range(len(st))])
    res = {"stories": int(len(st)), "settings": {}}
    for K in [16, 64]:
        pcs = evec[:, :K].astype(np.float32)
        Z = W @ pcs                                                  # [stories, 20, K]
        X = {"mean": np.einsum("ns,nsk->nk", wt, Z), "order": Z.reshape(len(st), -1), "bag": np.take_along_axis(Z, perm[:, :, None], 1).reshape(len(st), -1)}
        say(f"\n---- K = {K} principal directions ({ev[:K].sum() / ev.sum():.1%} of the variance of the parts); inputs: mean {K}, order and bag {N_WIN * K}")
        out = {}
        for k in [k for k in T if k != "vote"] + ["vote"]:
            t = T[k]
            hits = {}
            for tgt, (c, r) in [("target", (t["c"], t["r"])), ("vote", (t["w"], t["l"]))]:
                for x in X:
                    hits[tgt, x] = (ca.cv_margins(X[x], loc[c], loc[r], SEED) > 0).astype(float)
            o = {"n": int(len(t["c"]))}
            for tgt in ["target", "vote"]:
                for x in X:
                    o[f"{tgt}: {x}"] = group_ci(hits[tgt, x], t["g"])
                o[f"{tgt}: order minus bag"] = group_ci(hits[tgt, "order"] - hits[tgt, "bag"], t["g"])
                o[f"{tgt}: order minus mean"] = group_ci(hits[tgt, "order"] - hits[tgt, "mean"], t["g"])
            o["order minus bag, target minus vote"] = group_ci((hits["target", "order"] - hits["target", "bag"]) - (hits["vote", "order"] - hits["vote", "bag"]), t["g"])
            o["order minus mean, target minus vote"] = group_ci((hits["target", "order"] - hits["target", "mean"]) - (hits["vote", "order"] - hits["vote", "mean"]), t["g"])
            out[k] = o
            f = lambda v: f"{100 * v[0]:4.1f}"
            d = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1][0]:+.1f}, {100 * v[1][1]:+.1f}]"
            say(f"\n{name(k)} (n {o['n']} pairs)")
            for tgt in (["target", "vote"] if k != "vote" else ["target"]):
                lab = name(k) if tgt == "target" else "vote, same pairs"
                say(f"   {lab:36s} mean {f(o[f'{tgt}: mean'])} | order {f(o[f'{tgt}: order'])} | bag {f(o[f'{tgt}: bag'])} | "
                    f"order minus bag {d(o[f'{tgt}: order minus bag'])} | order minus mean {d(o[f'{tgt}: order minus mean'])}")
            if k != "vote":
                say(f"   gain from order, {name(k)} minus vote: vs bag {d(o['order minus bag, target minus vote'])} | vs mean {d(o['order minus mean, target minus vote'])}")
        res["settings"][f"K={K}"] = {"share_of_variance": float(ev[:K].sum() / ev.sum()), "targets": out}
    json.dump(res, open(f"{OUT}/order.json", "w"), indent=1)
    say(f"\nwrote {OUT}/order.json")


# ---------------------------------------------------------------- erase

def remove(Z, v):
    v = v / np.linalg.norm(v)
    Z -= np.outer(Z @ v, v).astype(np.float32)


def part_erase(data, T):
    LOG[0] = f"{OUT}/log_erase.txt"
    open(LOG[0], "w").close()
    say("======== erase (exploratory): do plot answers survive removing the vote's directions, and the reverse?")
    run = data.run
    Z0 = rows_of(np.load(f"{DATA}/cache/litbench/dense.npy", mmap_mode="r"), run.o)
    mu, sd = Z0[run.tr_rows].mean(0), Z0[run.tr_rows].std(0)
    sd[sd < 1e-6] = 1.0
    Z0 = ((Z0 - mu) / sd).astype(np.float32)
    te_c, te_r, te_g = run.te.c.to_numpy(), run.te.r.to_numpy(), run.te.group.to_numpy()
    targets = [k for k in T if k != "vote"]
    res = {"A_vote_directions_removed": {}, "B_plot_directions_removed": {}}

    def judged_acc(Z):
        o = {}
        for k in targets:
            t = T[k]
            o[k] = group_ci((ca.cv_margins(Z, t["c"], t["r"], SEED) > 0).astype(float), t["g"])
        return o

    def vote_fit(Z):
        w, lam, _ = fit_path(Z, run.tr, run.va, LAMS)
        s = Z @ w.astype(np.float32)
        hit = ((s[te_c] - s[te_r]) > 0).astype(float)
        return w, hit

    # ---- A
    say("\nA. vote directions removed one at a time (each fitted on the training pairs), then the judged targets predicted (5 folds)")
    CHECK = [0, 1, 5, 10, 20]
    Z, Zr = Z0.copy(), Z0.copy()
    rng = np.random.default_rng(SEED + 11)
    R = np.linalg.qr(rng.standard_normal((HIDDEN, max(CHECK))))[0].T          # orthonormal random directions
    vote_acc, A = [], {}
    for i in range(max(CHECK) + 1):
        if i in CHECK:
            t0 = time.time()
            a = judged_acc(Z)
            ar = judged_acc(Zr) if i > 0 else a
            A[i] = {"vote_directions": a, "random_directions": ar}
            line = " | ".join(f"{name(k)[:16]} {100 * a[k][0]:4.1f} (random {100 * ar[k][0]:4.1f})" for k in targets)
            say(f"   {i:2d} directions removed, judged targets (5 folds): {line} ({time.time() - t0:.0f}s)")
        if i == max(CHECK):
            break
        t0 = time.time()
        w, hit = vote_fit(Z)
        va = group_ci(hit, te_g)
        vote_acc.append(va)
        say(f"      round {i + 1:2d}: vote probe on the current activations, test {100 * va[0]:.1f}% [{100 * va[1][0]:.1f}, {100 * va[1][1]:.1f}] ({time.time() - t0:.0f}s); its direction is removed")
        remove(Z, w)
        remove(Zr, R[i])
    _, hit = vote_fit(Z)
    va_after = group_ci(hit, te_g)
    say(f"   vote probe after {max(CHECK)} directions removed: test {100 * va_after[0]:.1f}% [{100 * va_after[1][0]:.1f}, {100 * va_after[1][1]:.1f}]")
    res["A_vote_directions_removed"] = {"vote_test_accuracy_each_round": vote_acc, "vote_test_accuracy_after_all": va_after,
                                        "judged_accuracy": {str(i): v for i, v in A.items()}}
    say("\n   drop from 0 removed (accuracy points), vote directions vs random directions, per target:")
    for k in targets:
        b0 = A[0]["vote_directions"][k][0]
        say(f"   {name(k):34s} " + " | ".join(f"{i:2d}: {100 * (A[i]['vote_directions'][k][0] - b0):+5.1f} (random {100 * (A[i]['random_directions'][k][0] - b0):+5.1f})" for i in CHECK[1:]))

    # ---- B
    say("\nB. plot directions removed (the panel's 'eight together' answer; fitted on the judged pairs), then the vote probe refitted on the training pairs")
    t = T["eight"]
    p = np.random.default_rng(SEED + 3).permutation(len(t["c"]))
    va_i, ft_i = p[:len(p) // 6], p[len(p) // 6:]
    Z, Zr = Z0.copy(), Z0.copy()
    w0, hit0 = vote_fit(Z0)
    B = {"vote_before": group_ci(hit0, te_g), "rounds": []}
    for i in range(10):
        w, lam, _ = fit_path(Z, (t["c"][ft_i], t["r"][ft_i]), (t["c"][va_i], t["r"][va_i]), LAMS)
        s = Z @ w.astype(np.float32)
        in_fit = acc(s[t["c"][ft_i]] - s[t["r"][ft_i]])
        val = acc(s[t["c"][va_i]] - s[t["r"][va_i]])
        B["rounds"].append({"fit_accuracy": in_fit, "choice_accuracy": val})
        say(f"   round {i + 1:2d}: plot probe accuracy on the pairs it was fitted on {100 * in_fit:.1f}%, on the pairs held for the strength {100 * val:.1f}%; direction removed")
        remove(Z, w)
        remove(Zr, R[i])
    _, hv = vote_fit(Z)
    _, hr = vote_fit(Zr)
    B["vote_after_plot_directions"] = group_ci(hv, te_g)
    B["vote_after_random_directions"] = group_ci(hr, te_g)
    B["plot_minus_random"] = group_ci(hv - hr, te_g)
    B["plot_minus_before"] = group_ci(hv - hit0, te_g)
    B["eight_together_after_plot_directions_5fold"] = group_ci((ca.cv_margins(Z, t["c"], t["r"], SEED) > 0).astype(float), t["g"])
    res["B_plot_directions_removed"] = B
    pr = lambda v: f"{100 * v[0]:.1f}% [{100 * v[1][0]:.1f}, {100 * v[1][1]:.1f}]"
    dd = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1][0]:+.1f}, {100 * v[1][1]:+.1f}]"
    say(f"   vote test accuracy: before {pr(B['vote_before'])} | after 10 plot directions {pr(B['vote_after_plot_directions'])} | after 10 random {pr(B['vote_after_random_directions'])}")
    say(f"   plot minus random {dd(B['plot_minus_random'])} | plot minus before {dd(B['plot_minus_before'])}")
    say(f"   check: 'eight together' predicted again after the 10 plot directions are removed (5 folds; the same pairs gave the directions, so this is optimistic about the removal): "
        f"{pr(B['eight_together_after_plot_directions_5fold'])}")
    json.dump(res, open(f"{OUT}/erase.json", "w"), indent=1)
    say(f"\nwrote {OUT}/erase.json")


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = [a for a in sys.argv[1:] if a in ("order", "erase")] or ["order", "erase"]
    data = oa.Data()
    T = judged(data)
    LOG[0] = f"{OUT}/log_targets.txt"
    open(LOG[0], "w").close()
    te = set(zip(data.run.te.c, data.run.te.r)) | set(zip(data.run.te.r, data.run.te.c))
    say("judged pairs per target: " + ", ".join(f"{name(k)} {len(t['c'])}" for k, t in T.items())
        + f" | judged pairs that are test pairs: {sum((a, b) in te for a, b in zip(T['vote']['c'], T['vote']['r']))} of {len(T['vote']['c'])}")
    for p in parts:
        {"order": part_order, "erase": part_erase}[p](data, T)


if __name__ == "__main__":
    main()
