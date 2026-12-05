"""Erasure with SAE features: do model-judged plot answers survive removing the SAE features the vote probe relies on?
Written 2026-12-04, after the dense erasure (litbench_shared.py erase) was read. Exploratory. The plan below was fixed
before the first run (and revised once after a pre-run Codex review, report/narrative/codex_review_sae_erasure.md);
every number it names is reported whatever it shows.

    PYTHONPATH=src .venv/bin/python src/litbench_shared_sae.py [--quick]

Inputs: log(1 + mean) of each SAE feature over the story (data/cache/litbench/whole_mean.npy), the 13,152 features kept
by the main SAE probe (weights_sae_mean.npz), for the 30,464 stories of the re-reading runs, standardised on their
training stories. Same stories, pairs and judged targets as the dense erasure.

A. Vote features removed, in rounds (batch recursive feature elimination). Each round: fit the pairwise vote probe on the
   current features (17,123 training pairs, strength chosen on validation pairs), record its test accuracy, then drop the
   features with the largest |weight| (on standardised inputs) until the cumulative count removed reaches the next
   checkpoint: 20, 100, 500, 2,000, 5,000. "Removing" a feature = dropping its column. This is a different intervention
   from the dense erasure (which projects out whole directions), not a stronger or weaker version of it.
   At 0 and at each checkpoint: predict each judged target (tension, turning point, eight together, clean language,
   dialogue) on the judged pairs, 5 folds (cv_margins), from the current features.
B. Control: at each checkpoint, two random feature sets (two fixed seeds) of the same size, matched to the removed set's
   training firing rates (same count from each of 10 firing-rate bins); the same vote and judged numbers.
Reported: accuracies with intervals that resample prompts; paired changes with intervals from resampling prompts
(each arm minus 0 removed; vote-features arm minus the mean of the two random arms); a length reference (share of
pairs in which the longer story is the one the label picks); the ids (and published descriptions, where saved) of the
removed features; the dense erasure's numbers beside them.
Read with care: SAE features are strongly correlated, so other features can stand in for dropped ones; keeping plot
prediction does not by itself show that vote and plot information are separate. Length is not controlled. All judged
pairs are vote test pairs. Linear decodability only; no intervention on the language model.

Writes results/litbench_shared/erase_sae.json, erase_sae_removed.csv, log_erase_sae.txt (with --quick: *_quick.*).
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import litbench_claims_analysis as ca
import litbench_order_analysis as oa
from litbench_shared import OUT, SEED, group_ci, judged, name
from litbench_story_level import rows_of
from probe_litbench import DATA, LAMS, RES, fit_path

CHECK = [0, 20, 100, 500, 2000, 5000]
SEEDS = [SEED + 21, SEED + 22]
QUICK = "--quick" in sys.argv
SUF = "_quick" if QUICK else ""
LOG = f"{OUT}/log_erase_sae{SUF}.txt"


def say(s=""):
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def pct(v):
    return f"{100 * v[0]:5.1f} [{100 * v[1][0]:.1f}, {100 * v[1][1]:.1f}]"


def main():
    open(LOG, "w").close()
    data = oa.Data()
    T = judged(data)
    run = data.run
    keep = np.load(f"{RES}/litbench_probe/weights_sae_mean.npz")["keep"]
    t0 = time.time()
    X = rows_of(np.load(f"{DATA}/cache/litbench/whole_mean.npy", mmap_mode="r"), run.o, keep)
    fire = (X[run.tr_rows] > 0).mean(0)                       # training firing rate of each kept feature
    mu, sd = X[run.tr_rows].mean(0), X[run.tr_rows].std(0)
    sd[sd < 1e-6] = 1.0
    X -= mu
    X /= sd
    nf = X.shape[1]
    say(f"SAE inputs: {X.shape[0]} stories x {nf} features, standardised on {len(run.tr_rows)} training stories ({time.time() - t0:.0f}s)")
    targets = [k for k in T if k != "vote"]
    te_c, te_r, te_g = run.te.c.to_numpy(), run.te.r.to_numpy(), run.te.group.to_numpy()

    jrows = np.unique(np.concatenate([np.concatenate([T[k]["c"], T[k]["r"]]) for k in targets]))
    jat = np.full(X.shape[0], -1)
    jat[jrows] = np.arange(len(jrows))
    XJ = X[jrows]
    say("judged pairs per target: " + ", ".join(f"{name(k)} {len(T[k]['c'])}" for k in targets) + f" | {len(jrows)} stories")
    lw = run.log_words
    res = {"checkpoints": CHECK[:3] if QUICK else CHECK, "features": int(nf), "length_reference": {}}
    for k in targets:
        t = T[k]
        res["length_reference"][k] = group_ci((lw[t["c"]] > lw[t["r"]]).astype(float), t["g"])
    say("length reference (the label's story is the longer one): " + ", ".join(f"{name(k)} {100 * v[0]:.1f}%" for k, v in res["length_reference"].items()))

    def judged_hits(cols):
        Z = np.ascontiguousarray(XJ[:, cols])
        return {k: (ca.cv_margins(Z, jat[T[k]["c"]], jat[T[k]["r"]], SEED) > 0).astype(float) for k in targets}

    def vote_hits(cols):
        Z = np.ascontiguousarray(X[:, cols])
        w, lam, _ = fit_path(Z, run.tr, run.va, LAMS)
        s = Z @ w.astype(np.float32)
        del Z
        return w, ((s[te_c] - s[te_r]) > 0).astype(float), lam

    bins = np.searchsorted(np.quantile(fire, np.linspace(0, 1, 11)[1:-1]), fire)          # 10 firing-rate bins
    checks = res["checkpoints"]
    H = {"vote_arm": {}, **{f"random_{s}": {} for s in SEEDS}}       # per checkpoint: {"vote": hits, k: hits}
    active, removed_ids = np.arange(nf), []
    removed = []
    for i, n_rm in enumerate(checks):
        tt = time.time()
        w, hv, lam = vote_hits(active)
        H["vote_arm"][n_rm] = {"vote": hv, **judged_hits(active)}
        for s in SEEDS:
            if n_rm == 0:
                H[f"random_{s}"][0] = H["vote_arm"][0]
                continue
            rng = np.random.default_rng(s + 1000 * n_rm)
            need = [int((bins[removed_ids] == b).sum()) for b in range(10)]
            pool = [np.flatnonzero(bins == b) for b in range(10)]
            short = sum(max(0, n - len(q)) for n, q in zip(need, pool))
            gone = np.concatenate([rng.choice(q, min(n, len(q)), replace=False) for n, q in zip(need, pool)])
            if short:
                rest = np.setdiff1d(np.arange(nf), gone)
                gone = np.concatenate([gone, rng.choice(rest, short, replace=False)])
                say(f"   (random seed {s}: {short} features taken outside their firing-rate bin, a bin being too small)")
            cols = np.setdiff1d(np.arange(nf), gone)
            _, hr, _ = vote_hits(cols)
            H[f"random_{s}"][n_rm] = {"vote": hr, **judged_hits(cols)}
        say(f"\n{n_rm:5d} removed ({len(active)} left), {time.time() - tt:.0f}s | vote: vote-features arm {pct(group_ci(hv, te_g))}, random arms "
            + ", ".join(pct(group_ci(H[f'random_{s}'][n_rm]['vote'], te_g)) for s in SEEDS))
        for k in targets:
            g = T[k]["g"]
            say(f"      {name(k)[:34]:34s} vote-features arm {pct(group_ci(H['vote_arm'][n_rm][k], g))} | random arms "
                + ", ".join(f"{100 * H[f'random_{s}'][n_rm][k].mean():.1f}" for s in SEEDS))
        res_out(res, H, checks[:i + 1], targets, T, te_g, removed, keep)               # save as we go
        if i + 1 < len(checks):
            top = np.argsort(-np.abs(w))[:checks[i + 1] - n_rm]
            for rank, j in enumerate(top):
                removed.append((i + 1, rank, int(keep[active[j]]), float(w[j])))
            removed_ids.extend(active[top].tolist())
            active = np.delete(active, top)

    say("\npaired changes (accuracy points, intervals resample prompts): vote-features arm minus 0 removed | random arms (mean) minus 0 | vote-features minus random")
    for k in ["vote"] + targets:
        g = te_g if k == "vote" else T[k]["g"]
        for n in checks[1:]:
            a = H["vote_arm"][n][k] - H["vote_arm"][0][k]
            r = np.mean([H[f"random_{s}"][n][k] for s in SEEDS], 0) - H["vote_arm"][0][k]
            ca_, cr, cd = group_ci(a, g), group_ci(r, g), group_ci(a - r, g)
            say(f"   {name(k)[:30]:30s} {n:5d}: {100 * ca_[0]:+5.1f} [{100 * ca_[1][0]:+.1f}, {100 * ca_[1][1]:+.1f}] | {100 * cr[0]:+5.1f} [{100 * cr[1][0]:+.1f}, {100 * cr[1][1]:+.1f}] "
                f"| {100 * cd[0]:+5.1f} [{100 * cd[1][0]:+.1f}, {100 * cd[1][1]:+.1f}]")

    R = pd.read_csv(f"{OUT}/erase_sae_removed{SUF}.csv")
    say("\nfirst 20 features removed (weight; published description where saved, written on general text, not checked):")
    for _, r in R.head(20).iterrows():
        say(f"   {r.feature:6d} {r.weight:+.4f} {str(r.description)[:110] if isinstance(r.description, str) else ''}")
    say(f"\nwritten {OUT}/erase_sae{SUF}.json")


def res_out(res, H, done, targets, T, te_g, removed, keep):
    out = dict(res)
    for arm in H:
        out[arm] = {}
        for n in done:
            h = H[arm][n]
            out[arm][str(n)] = {"vote": group_ci(h["vote"], te_g), "judged": {k: group_ci(h[k], T[k]["g"]) for k in targets}}
            if n > 0:
                out[arm][str(n)]["change_from_0"] = {k: group_ci(h[k] - H["vote_arm"][0][k], te_g if k == "vote" else T[k]["g"]) for k in ["vote"] + targets}
    try:
        out["dense_erasure_for_comparison"] = json.load(open(f"{OUT}/erase.json"))["A_vote_directions_removed"]
    except (OSError, KeyError):
        pass
    json.dump(out, open(f"{OUT}/erase_sae{SUF}.json", "w"), indent=1)
    desc = json.load(open(f"{RES}/litbench_probe/descriptions.json"))
    Rm = pd.DataFrame(removed, columns=["round", "rank_in_round", "feature", "weight"])
    Rm["description"] = Rm.feature.astype(str).map(lambda f: (desc.get(f) or {}).get("description", "")).str.strip()
    Rm.to_csv(f"{OUT}/erase_sae_removed{SUF}.csv", index=False)


if __name__ == "__main__":
    main()
