"""Order: the model's surprise, slow features and the story path. Analysis of notebooks/litbench_order_colab.ipynb.

    PYTHONPATH=src .venv/bin/python src/litbench_order_analysis.py            # all parts; or name some: surprise slow path

The notebook read the 30,464 stories of the story-level run again. Test and validation stories (10,494) were read twice,
as written and with their sentences shuffled; training stories as written only. The measures below were fixed in the
README before the run ("Order: surprise, slow features and the story path"); this file computes exactly those. Anything
added later is marked "added" in the log.

surprise  per story, from the model's own forecasts (nats):
            order benefit        mean surprisal per token of the shuffled text minus the text as written
            benefit late-early   the order benefit of the last third of the sentences minus the first third
            surprise peaks       90th percentile minus median of the sentences' mean surprisal, as written
            shift                mean shift per token (how far a token moves the forecast), as written minus shuffled
            entropy fall         mean entropy in the last third of the sentences minus the first third, as written
slow      the Temporal SAE (Bhalla and others 2025): 3,276 "slow" features, 13,108 "fast" ones
            story probes on slow, fast and both, next to Gemma Scope and the dense mean, on the same pairs
            the same probes trained on validation stories, as written and shuffled
            per feature, the correlation over stories of its mean as written and shuffled
path      the layer-12 activation in 20 equal parts of the story, in order
            step, spread, order ratio, novelty late minus early, return; each as written minus shuffled
            an order-aware probe (20 parts x 64 principal directions) against the mean probe, and read with the
            parts in a random order

Targets for the per-story measures: (a) the vote, explored on the validation pairs and confirmed on the test pairs;
(b) the judges' answers to the eight plot questions (results/litbench_claims), explored on the 500 pairs the judges read
first and confirmed on the 500 new pairs. Both with the story's length and the story probe's score held fixed. A measure
counts as confirmed if its interval excludes zero in the confirmation set, in the direction seen in the exploration set.

Writes results/litbench_order/: <part>.json, log_<part>.txt, measures.csv (one row per story), relate_<part>.csv.
The first call builds data/cache/litbench_order/ from the downloaded files (about 5 GB).
"""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit

import litbench_story_level as sl
from common import cluster_ci
from litbench_story_level import Run, fit, original, read_with, rows_of, show_gain, show_stack
from probe_litbench import DATA, LAMS, MIN_ACTIVE, RES, acc, fit_path, load_pairs

SRC = f"{DATA}/features/litbench_L12_order"
OC = f"{DATA}/cache/litbench_order"
OUT = f"{RES}/litbench_order"
CLAIMS = f"{RES}/litbench_claims"
SEED, N_WIN, HIDDEN, N_FEAT, N_SLOW, N_PC = 230, 20, 2304, 16384, 3276, 64
MIN_SENT = 10                    # sentence-based measures need at least this many sentences
JUDGES = ["kimi-k2.5", "glm-5"]
say = sl.say


# ---------------------------------------------------------------- cache

def build_cache():
    """One pass over the downloaded files: arrays that can be opened without unpacking everything again."""
    files = sorted(glob.glob(f"{SRC}/chunk_*.npz"))
    assert files, f"no files in {SRC}"
    os.makedirs(OC, exist_ok=True)
    head = []
    for f in files:
        with np.load(f) as z:
            head.append((len(z["keys"]), int(z["both"].sum())))
    M, B = sum(h[0] for h in head), sum(h[1] for h in head)
    print(f"building {OC}: {M} stories, {B} read both ways, {len(files)} files", flush=True)
    mm = lambda name, shape: np.lib.format.open_memmap(f"{OC}/{name}.npy", mode="w+", dtype=np.float16, shape=shape)
    win, win_s = mm("win", (M, N_WIN, HIDDEN)), mm("win_shuf", (B, N_WIN, HIDDEN))
    tm, tm_s = mm("tsae_mean", (M, N_FEAT)), mm("tsae_mean_shuf", (B, N_FEAT))
    meta = {k: [] for k in ["keys", "order", "both", "n_sent", "n_tokens", "truncated", "tsae_fve", "tsae_l0", "tsae_l0_slow",
                            "n_tokens_shuf", "tsae_fve_shuf", "tsae_l0_shuf", "tsae_l0_slow_shuf"]}
    tok = {k: [] for k in ["surp", "ent", "shift", "sent", "surp_shuf", "ent_shuf", "shift_shuf", "sent_shuf"]}
    i = j = 0
    t0 = time.time()
    for n, f in enumerate(files):
        with np.load(f) as z:
            m, b = len(z["keys"]), int(z["both"].sum())
            assert not b or z["both"][:b].all(), "stories read both ways are expected first in a file"
            win[i:i + m], tm[i:i + m] = z["win"], z["tsae_mean"]
            for k in ["keys", "order", "both", "n_sent", "n_tokens", "truncated", "tsae_fve", "tsae_l0", "tsae_l0_slow"]:
                meta[k].append(z[k])
            if b:
                win_s[j:j + b], tm_s[j:j + b] = z["win_shuf"], z["tsae_mean_shuf"]
                for k in ["n_tokens_shuf", "tsae_fve_shuf", "tsae_l0_shuf", "tsae_l0_slow_shuf"]:
                    meta[k].append(z[k])
                for k in tok:
                    tok[k].append(z[k])
                assert len(z["surp"]) == z["n_tokens"][z["both"]].sum() == len(z["sent"])
                assert len(z["surp_shuf"]) == z["n_tokens_shuf"].sum() == len(z["sent_shuf"])
            i, j = i + m, j + b
        if n % 10 == 9 or n == len(files) - 1:
            print(f"  {n + 1}/{len(files)} files | {time.time() - t0:.0f}s", flush=True)
    for a in (win, win_s, tm, tm_s):
        a.flush()
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    assert (meta["order"] == np.arange(M)).all(), "stories are not in the notebook's order"
    assert meta["both"][:B].all() and not meta["both"][B:].any(), "stories read both ways are expected first"
    open(f"{OC}/keys.txt", "w").write("\n".join(meta.pop("keys").tolist()) + "\n")
    np.savez(f"{OC}/meta.npz", **meta)
    np.savez(f"{OC}/tokens.npz", **{k: np.concatenate(v) for k, v in tok.items()})
    json.dump({"stories": M, "both": B, "files": len(files)}, open(f"{OC}/done.json", "w"))
    print(f"cache written in {time.time() - t0:.0f}s", flush=True)


class Data:
    def __init__(self):
        if not os.path.exists(f"{OC}/done.json"):
            build_cache()
        self.keys = open(f"{OC}/keys.txt").read().split()
        self.meta = dict(np.load(f"{OC}/meta.npz"))
        self.M, self.B = len(self.keys), int(self.meta["both"].sum())
        P0, S, _ = load_pairs()
        self.run = Run(self.keys, P0, S)
        self.S = S
        self.sc = pd.read_csv(f"{RES}/litbench_probe/scores.csv", usecols=["key", "sae_mean", "dense"]).set_index("key").reindex(self.keys)
        g = np.full(self.M, -1)                      # a story's prompt, for intervals that resample prompts
        for col in ["c", "r"]:
            g[self.run.P[col].to_numpy()] = self.run.P.group.to_numpy()
        self.group = g

    def open(self, name):
        return np.load(f"{OC}/{name}.npy", mmap_mode="r")


# ---------------------------------------------------------------- measures against the vote and the judges

def logit_coef(D, ridge=1e-6, iters=30):
    """Coefficients b that maximise the mean of log sigmoid(D @ b): each row of D is 'the story that was picked minus the other'."""
    b = np.zeros(D.shape[1])
    for _ in range(iters):
        p = expit(-(D @ b))                         # the gradient's weight for each pair
        g = D.T @ p / len(D) - ridge * b
        H = (D * (p * (1 - p))[:, None]).T @ D / len(D) + ridge * np.eye(D.shape[1])
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def relate_one(x, cov, c, r, groups, n_boot=1000):
    """One measure against one choice between two stories (c was picked, r was not).

    x and the columns of cov are per-story numbers, already in SD units. Returns the share of pairs in which the picked
    story has the higher x, and the coefficient of x in a logistic model of the choice with cov held fixed (per SD of x)."""
    ok = np.isfinite(x[c]) & np.isfinite(x[r])
    c, r, groups = c[ok], r[ok], np.asarray(groups)[ok]
    if len(c) < 50:
        return None
    d = x[c] - x[r]
    D = np.column_stack([d] + [v[c] - v[r] for v in cov])
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    hi, co, raw, ln = [], [], [], []
    hit = (d > 0) + 0.5 * (d == 0)
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        hi.append(hit[idx].mean())
        co.append(logit_coef(D[idx])[0])
        raw.append(logit_coef(D[idx][:, :1])[0])
        ln.append(logit_coef(D[idx][:, :2])[0])
    pc = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"n": int(len(c)), "picked_is_higher": float(hit.mean()), "picked_ci": pc(hi), "coef_alone": float(logit_coef(D[:, :1])[0]), "coef_alone_ci": pc(raw),
            "coef_length_fixed": float(logit_coef(D[:, :2])[0]), "coef_length_fixed_ci": pc(ln), "coef": float(logit_coef(D)[0]), "coef_ci": pc(co)}


def zs(v, rows):
    """v in SD units of the given stories (NaN stays NaN)."""
    m, s = np.nanmean(v[rows]), np.nanstd(v[rows])
    return (v - m) / (s if s > 0 else 1.0)


def claims_targets(data):
    """The judges' answers to the eight plot questions: for each, the pairs where the panel picks a side, as (more, less)."""
    at = {k: i for i, k in enumerate(data.keys)}
    items = json.load(open(f"{CLAIMS}/items.json"))
    ids = [x["id"] for x in items]
    P = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k not in ("a", "b", "prompt")} for l in open(f"{CLAIMS}/pairs.jsonl")])
    ans = {j: {r["id"]: r for r in map(json.loads, open(f"{CLAIMS}/answers_{j}.jsonl")) if "error" not in r} for j in JUDGES}
    P = P[P.id.isin(set.intersection(*[set(a) for a in ans.values()]))].reset_index(drop=True)
    assert P.winner_key.isin(at).all() and P.loser_key.isin(at).all(), "a judged pair is not in this run"
    code = {"A": 1, "B": -1, "same": 0}
    flip = np.where((P.a_is == "winner").to_numpy(), 1, -1)[:, None]
    panel = np.sign(sum(np.array([[code[ans[j][i][p]] for p in ids] for i in P.id]) for j in JUDGES)) * flip      # +1: the winner has more
    iw, il = P.winner_key.map(at).to_numpy(), P.loser_key.map(at).to_numpy()
    plot = [x for x in items if x["kind"] == "plot"]
    out = {}
    cols = {x["property"]: panel[:, ids.index(x["id"])] for x in plot}
    cols["the eight together (the story with more of them)"] = np.sign(np.column_stack(list(cols.values())).sum(1))
    for name, t in cols.items():
        use = t != 0
        out[name] = dict(c=np.where(t > 0, iw, il)[use], r=np.where(t > 0, il, iw)[use], before=P.judged_before.to_numpy()[use], group=P.group.to_numpy()[use])
    return out


def relate_all(data, measures, part, res):
    """Every measure against the vote (validation pairs, then test pairs) and the judges' plot answers (earlier pairs, then new)."""
    run = data.run
    both = np.arange(data.B)
    cov = [zs(run.log_words, both), zs(data.sc.sae_mean.to_numpy(), both)]
    rows = []
    va, te = run.P[run.P.split == "val"], run.te
    targets = [("the vote", "explore (validation pairs)", va.c.to_numpy(), va.r.to_numpy(), va.group.to_numpy()),
               ("the vote", "confirm (test pairs)", te.c.to_numpy(), te.r.to_numpy(), te.group.to_numpy())]
    for name, t in claims_targets(data).items():
        for label, m in [("explore (500 earlier pairs)", t["before"]), ("confirm (500 new pairs)", ~t["before"])]:
            targets.append((f"judges: {name}", label, t["c"][m], t["r"][m], t["group"][m]))
    for mname, v in measures.items():
        x = zs(v, both)
        for target, stage, c, r, g in targets:
            # the probe's score is left out for the vote in neither stage: it is held fixed as the README says
            o = relate_one(x, cov, c, r, g)
            if o:
                rows.append({"measure": mname, "target": target, "stage": stage, **o})
    T = pd.DataFrame(rows)
    T["lo"], T["hi"] = [c[0] for c in T.coef_ci], [c[1] for c in T.coef_ci]
    T["len_lo"], T["len_hi"] = [c[0] for c in T.coef_length_fixed_ci], [c[1] for c in T.coef_length_fixed_ci]
    T.drop(columns=["picked_ci", "coef_alone_ci", "coef_ci", "coef_length_fixed_ci"]).to_csv(f"{OUT}/relate_{part}.csv", index=False, float_format="%.4g")
    verdicts, n_tests = [], 0
    say("\n-- each measure against a choice between two stories. 'higher' = share of pairs where the picked story (the winner, or the story the judges say has more)")
    say("   has the higher value. 'alone', 'length fixed' and 'held fixed' = coefficient per SD of the measure in a logistic model of the choice: alone, with the story's length,")
    say("   and with length and the story probe's score (the version fixed before the run). 'length fixed' was added after the first look, to see which of the two does the work.")
    for mname in measures:
        say(f"\n{mname}")
        for target in pd.unique(T.target):
            x = T[(T.measure == mname) & (T.target == target)]
            if len(x) < 2:
                continue
            e, c = x[x.stage.str.startswith("explore")].iloc[0], x[x.stage.str.startswith("confirm")].iloc[0]
            n_tests += 1
            confirmed = bool(np.sign(e.coef) == np.sign(c.coef) and (c.lo > 0 or c.hi < 0))
            alone_ok = bool(np.sign(e.coef_alone) == np.sign(c.coef_alone) and (c.coef_alone_ci[0] > 0 or c.coef_alone_ci[1] < 0))
            verdicts.append({"measure": mname, "target": target, "confirmed_with_length_and_probe_held_fixed": confirmed, "confirmed_alone": alone_ok,
                             "explore_coef": float(e.coef), "confirm_coef": float(c.coef), "confirm_ci": [float(c.lo), float(c.hi)],
                             "explore_coef_alone": float(e.coef_alone), "confirm_coef_alone": float(c.coef_alone), "confirm_alone_ci": c.coef_alone_ci,
                             "confirm_coef_length_fixed": float(c.coef_length_fixed), "confirm_length_fixed_ci": c.coef_length_fixed_ci,
                             "confirm_picked_is_higher": float(c.picked_is_higher), "confirm_picked_ci": c.picked_ci, "n_explore": int(e.n), "n_confirm": int(c.n)})
            say(f"   {target[:58]:58s} explore n {e.n:4d}: higher {100 * e.picked_is_higher:4.1f}%, alone {e.coef_alone:+.3f}, held fixed {e.coef:+.3f} | "
                f"confirm n {c.n:4d}: higher {100 * c.picked_is_higher:4.1f}% [{100 * c.picked_ci[0]:.1f}, {100 * c.picked_ci[1]:.1f}], alone {c.coef_alone:+.3f} "
                f"[{c.coef_alone_ci[0]:+.3f}, {c.coef_alone_ci[1]:+.3f}], length fixed {c.coef_length_fixed:+.3f} [{c.len_lo:+.3f}, {c.len_hi:+.3f}], "
                f"held fixed {c.coef:+.3f} [{c.lo:+.3f}, {c.hi:+.3f}] {'CONFIRMED' if confirmed else ''}")
    n_conf = sum(v["confirmed_with_length_and_probe_held_fixed"] for v in verdicts)
    say(f"\n{n_conf} of {n_tests} tests confirmed with length and the probe's score held fixed ({sum(v['confirmed_alone'] for v in verdicts)} without them). "
        f"With no real effect anywhere, about {0.025 * n_tests:.1f} of {n_tests} would pass by chance.")
    res["relate"] = {"tests": n_tests, "confirmed": n_conf, "expected_by_chance": 0.025 * n_tests, "verdicts": verdicts}


def describe(data, name, v, res, rows=None):
    """Mean of a per-story measure over the stories read both ways, with an interval that resamples prompts."""
    rows = np.arange(data.B) if rows is None else rows
    ok = rows[np.isfinite(v[rows])]
    ci = cluster_ci(data.group[ok], lambda i: float(v[ok][i].mean()), n_boot=1000)
    res.setdefault("levels", {})[name] = {"stories": int(len(ok)), "mean": float(v[ok].mean()), "ci95": ci, "median": float(np.median(v[ok])),
                                           "share_above_zero": float((v[ok] > 0).mean())}
    say(f"   {name:46s} n {len(ok):5d} | mean {v[ok].mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | median {np.median(v[ok]):+.4f} | above zero in {(v[ok] > 0).mean():.1%} of stories")


def save_measures(data, measures, part):
    path = f"{OUT}/measures.csv"
    T = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame({"key": data.keys[:data.B]})
    for k, v in measures.items():
        T[f"{part}: {k}"] = v[:data.B]
    T.to_csv(path, index=False, float_format="%.6g")


def finish(part, res):
    json.dump(res, open(f"{OUT}/{part}.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"wrote {OUT}/{part}.json")


# ---------------------------------------------------------------- part 1: surprise

def part_surprise(data):
    sl.LOG[0] = f"{OUT}/log_surprise.txt"
    open(sl.LOG[0], "w").close()
    say("======== surprise: the model's own forecasts, as written and with the sentences shuffled")
    B, meta = data.B, data.meta
    tk = dict(np.load(f"{OC}/tokens.npz"))
    na, ns = meta["n_tokens"][:B].astype(np.int64), meta["n_tokens_shuf"].astype(np.int64)
    pa, ps = np.concatenate([[0], np.cumsum(na)]), np.concatenate([[0], np.cumsum(ns)])
    n_sent, trunc = meta["n_sent"][:B], meta["truncated"][:B] | (ns >= 4095)
    res = {"stories": B, "tokens_as_written": int(na.sum()), "tokens_shuffled": int(ns.sum()), "truncated_left_out": int(trunc.sum()),
           "fewer_than_min_sentences": int((n_sent < MIN_SENT).sum()), "min_sentences": MIN_SENT}
    say(f"{B} stories read both ways | {na.sum() / 1e6:.2f} million tokens as written, {ns.sum() / 1e6:.2f} million shuffled | "
        f"cut at 4,096 tokens (left out): {trunc.sum()} | fewer than {MIN_SENT} sentences (left out of the sentence-based measures): {(n_sent < MIN_SENT).sum()}")
    names = ["order benefit", "order benefit, last third minus first third", "surprise peaks", "shift, as written minus shuffled", "entropy fall, last third minus first third"]
    extra = ["surprisal as written", "surprisal shuffled", "order benefit, first third", "order benefit, last third"]
    M = {k: np.full(B, np.nan) for k in names + extra}
    f = lambda k, a, b: tk[k][a:b].astype(np.float64)
    for i in range(B):
        if trunc[i] or na[i] < 20:
            continue
        sa, ss = f("surp", pa[i], pa[i + 1]), f("surp_shuf", ps[i], ps[i + 1])
        M["surprisal as written"][i], M["surprisal shuffled"][i] = sa.mean(), ss.mean()
        M["order benefit"][i] = ss.mean() - sa.mean()
        M["shift, as written minus shuffled"][i] = f("shift", pa[i], pa[i + 1]).mean() - f("shift_shuf", ps[i], ps[i + 1]).mean()
        n = int(n_sent[i])
        if n < MIN_SENT:
            continue
        ea, es = tk["sent"][pa[i]:pa[i + 1]].astype(np.int64), tk["sent_shuf"][ps[i]:ps[i + 1]].astype(np.int64)
        first_a, last_a, first_s, last_s = ea < n / 3, ea >= 2 * n / 3, es < n / 3, es >= 2 * n / 3
        if min(first_a.sum(), last_a.sum(), first_s.sum(), last_s.sum()) == 0:
            continue
        b_first, b_last = ss[first_s].mean() - sa[first_a].mean(), ss[last_s].mean() - sa[last_a].mean()
        M["order benefit, first third"][i], M["order benefit, last third"][i] = b_first, b_last
        M["order benefit, last third minus first third"][i] = b_last - b_first
        cnt = np.bincount(ea, minlength=n).astype(float)
        per = np.bincount(ea, sa, minlength=n)[cnt > 0] / cnt[cnt > 0]
        M["surprise peaks"][i] = np.percentile(per, 90) - np.median(per)
        en = f("ent", pa[i], pa[i + 1])
        M["entropy fall, last third minus first third"][i] = en[last_a].mean() - en[first_a].mean()
    say("\n-- levels (nats per token)")
    for k in extra[:2] + names + extra[2:]:
        describe(data, k, M[k], res)
    relate_all(data, {k: M[k] for k in names}, "surprise", res)
    save_measures(data, M, "surprise")
    finish("surprise", res)


# ---------------------------------------------------------------- part 2: slow features

def val_split(run):
    """The validation pairs cut by prompt into a part to fit on (about 80%) and a part to choose the L2 strength on."""
    va = run.P[run.P.split == "val"]
    h = va.group.map(lambda g: int(hashlib.md5(f"{SEED}:valsplit:{g}".encode()).hexdigest(), 16) % 5).to_numpy()
    pick = lambda m: (va.c.to_numpy()[m], va.r.to_numpy()[m])
    return pick(h != 0), pick(h == 0)


def fit_small(run, X, tr, va):
    """A pairwise probe fitted on the pairs tr, strength chosen on va. X is not changed. Returns a function that scores stories."""
    rows = np.union1d(*tr)
    mu, sd = X[rows].mean(0, dtype=np.float64), X[rows].std(0, dtype=np.float64)
    sd[sd < 1e-6] = 1.0
    scale = lambda A: ((A - mu) / sd).astype(np.float32)
    w, lam, _ = fit_path(scale(X), tr, va, LAMS)
    return lambda A: scale(A) @ w.astype(np.float32)


def part_slow(data):
    sl.LOG[0] = f"{OUT}/log_slow.txt"
    open(sl.LOG[0], "w").close()
    say("======== slow features: the Temporal SAE (first 3,276 features trained to stay alike on neighbouring tokens)")
    run, B, meta = data.run, data.B, data.meta
    res, scores = {"stories": run.M, "pairs": run.counts, "models": {}}, {}
    fve, l0, l0s = meta["tsae_fve"], meta["tsae_l0"], meta["tsae_l0_slow"]
    res["fit_of_the_dictionary"] = {"share_of_variance_rebuilt": {"mean": float(fve.mean()), "median": float(np.median(fve)), "p05": float(np.percentile(fve, 5)), "lowest": float(fve.min()),
                                                                  "stories_below_0.3": int((fve < 0.3).sum())},
                                    "features_active_per_token": {"mean": float(l0.mean()), "of_which_slow": float(l0s.mean())},
                                    "shuffled_text": {"share_of_variance_rebuilt": float(meta["tsae_fve_shuf"].mean()), "features_active_per_token": float(meta["tsae_l0_shuf"].mean()),
                                                      "of_which_slow": float(meta["tsae_l0_slow_shuf"].mean())}}
    say(f"fit of the dictionary on our stories: share of the variance rebuilt, mean {fve.mean():.3f}, median {np.median(fve):.3f}, 5th percentile {np.percentile(fve, 5):.3f}, "
        f"lowest {fve.min():.3f}, below 0.3 in {(fve < 0.3).sum()} stories | features active per token {l0.mean():.1f}, of which slow {l0s.mean():.1f}")
    say(f"   on the shuffled text: variance rebuilt {meta['tsae_fve_shuf'].mean():.3f}, active per token {meta['tsae_l0_shuf'].mean():.1f}, of which slow {meta['tsae_l0_slow_shuf'].mean():.1f}")
    say(f"   variance rebuilt against story length (Spearman): {pd.Series(fve).corr(pd.Series(meta['n_tokens'].astype(float)), method='spearman'):+.2f}")
    say(f"{run.M:,} stories | pairs {run.counts}")

    T = np.asarray(data.open("tsae_mean"), np.float32)
    np.log1p(T, out=T)                                                      # log(1 + mean), as for Gemma Scope
    fire = (T[run.tr_rows] > 0).mean(0)
    keep = np.flatnonzero(fire >= MIN_ACTIVE)
    slow, fast = keep[keep < N_SLOW], keep[keep >= N_SLOW]
    res["features_kept"] = {"slow": int(len(slow)), "fast": int(len(fast)), "rule": f"active in at least {MIN_ACTIVE:.0%} of the training stories"}
    say(f"Temporal SAE features active in at least {MIN_ACTIVE:.0%} of the training stories: slow {len(slow)} of {N_SLOW}, fast {len(fast)} of {N_FEAT - N_SLOW}")

    say("\n-- probes trained on the training pairs (text as written)")
    o = original(run, res, scores)
    models = {}
    for name, cols in [("temporal slow", slow), ("temporal fast", fast), ("temporal both", keep)]:
        models[name] = fit(run, name, T[:, cols].copy(), res, scores)
    say("")
    for a, b in [("temporal slow", "original sae"), ("temporal fast", "original sae"), ("temporal both", "original sae"), ("temporal slow", "temporal fast"), ("temporal both", "original dense")]:
        show_gain(run, res, f"{a} minus {b}", a, b, scores)
    show_stack(run, res, "temporal fast", "temporal slow", scores)
    show_stack(run, res, "original sae", "temporal slow", scores)

    # the strongest slow features, with the published explanations (text from the dictionary's authors; data, not checked by us)
    try:
        expl = json.load(open(f"{SRC}/tsae_explanations.json"))
        get = lambda i: " ".join(str(expl.get(str(i), expl[i] if isinstance(expl, list) and i < len(expl) else "")).split())[:90]
        w = models["temporal slow"]["w"]
        top = np.argsort(-np.abs(w))[:12]
        res["strongest_slow_features"] = [{"feature": int(slow[i]), "weight": float(w[i]), "published_explanation": get(int(slow[i]))} for i in top]
        say("\n-- the 12 slow features with the largest weights in the slow probe (explanations as published with the dictionary)")
        for r in res["strongest_slow_features"]:
            say(f"   {r['feature']:5d} {r['weight']:+.4f}  {r['published_explanation']}")
    except Exception as e:
        say(f"(explanations not read: {type(e).__name__}: {e})")

    say("\n-- probes trained on validation stories (about 80% of the validation prompts to fit, the rest to choose the strength), tested on the test pairs")
    say("   'as written' and 'shuffled' use the same stories and pairs; 'shuffled' is trained and tested on the shuffled text")
    tr, va = val_split(run)
    te_c, te_r, te_g = run.te.c.to_numpy(), run.te.r.to_numpy(), run.te.group.to_numpy()
    res["trained_on_validation_stories"] = {"pairs_to_fit": int(len(tr[0])), "pairs_to_choose_strength": int(len(va[0])), "test_pairs": int(len(te_c)), "inputs": {}}
    say(f"   pairs to fit {len(tr[0])}, to choose the strength {len(va[0])}, test {len(te_c)}")
    Ts = np.asarray(data.open("tsae_mean_shuf"), np.float32)
    np.log1p(Ts, out=Ts)
    L = lambda cache, name: np.load(f"{DATA}/cache/{cache}/{name}.npy", mmap_mode="r")
    at_s = {k: i for i, k in enumerate(open(f"{DATA}/cache/litbench_shuffled/keys.txt").read().split())}
    rs = np.array([at_s[k] for k in data.keys[:B]])
    inputs = {"temporal slow": (T[:B][:, slow], Ts[:, slow]), "temporal fast": (T[:B][:, fast], Ts[:, fast]), "temporal both": (T[:B][:, keep], Ts[:, keep]),
              "Gemma Scope": (rows_of(L("litbench", "whole_mean"), run.o[:B], o["keep"]), rows_of(L("litbench_shuffled", "whole_mean"), rs, o["keep"])),
              "dense mean": (rows_of(L("litbench", "dense"), run.o[:B]), rows_of(L("litbench_shuffled", "dense"), rs))}
    hits = {}
    for name, (Xa, Xs) in inputs.items():
        fa, fs = fit_small(run, Xa, tr, va), fit_small(run, Xs, tr, va)
        m = {"as written": fa(Xa), "shuffled": fs(Xs), "as-written probe on shuffled text": fa(Xs)}
        row = {}
        for k, s in m.items():
            mar = s[te_c] - s[te_r]
            hits[name, k] = (mar > 0).astype(float)
            row[k] = {"accuracy": acc(mar), "ci95": cluster_ci(te_g, lambda i: acc(mar[i]), n_boot=1000)}
        for k in ["shuffled", "as-written probe on shuffled text"]:
            d = hits[name, k] - hits[name, "as written"]
            row[f"{k} minus as written"] = {"difference": float(d.mean()), "ci95": cluster_ci(te_g, lambda i: float(d[i].mean()), n_boot=1000)}
        res["trained_on_validation_stories"]["inputs"][name] = row
        g1, g2 = row["shuffled minus as written"], row["as-written probe on shuffled text minus as written"]
        say(f"   {name:14s} as written {row['as written']['accuracy']:.3f} [{row['as written']['ci95'][0]:.3f}, {row['as written']['ci95'][1]:.3f}] | shuffled {row['shuffled']['accuracy']:.3f} "
            f"({g1['difference']:+.3f} [{g1['ci95'][0]:+.3f}, {g1['ci95'][1]:+.3f}]) | as-written probe on shuffled text {row['as-written probe on shuffled text']['accuracy']:.3f} "
            f"({g2['difference']:+.3f} [{g2['ci95'][0]:+.3f}, {g2['ci95'][1]:+.3f}])")
    for k in ["shuffled", "as-written probe on shuffled text"]:
        d = (hits["temporal slow", k] - hits["temporal slow", "as written"]) - (hits["temporal fast", k] - hits["temporal fast", "as written"])
        ci = cluster_ci(te_g, lambda i: float(d[i].mean()), n_boot=1000)
        res["trained_on_validation_stories"][f"loss of slow minus loss of fast, {k}"] = {"difference": float(d.mean()), "ci95": ci}
        say(f"   change of slow minus change of fast, {k}: {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    say("\n-- per feature: correlation over the 10,494 stories of its mean as written and its mean shuffled (features active in at least 5% of these stories)")
    def stability(Aw, As, cols, block=1024):
        """For the given features: correlation over stories of the value as written and shuffled, and the ratio of the mean levels."""
        r, lv = np.empty(len(cols)), np.empty(len(cols))
        for i in range(0, len(cols), block):
            a, s = Aw[:, cols[i:i + block]].astype(np.float64), As[:, cols[i:i + block]].astype(np.float64)
            lv[i:i + block] = np.expm1(s).mean(0) / np.maximum(np.expm1(a).mean(0), 1e-12)
            a -= a.mean(0); s -= s.mean(0)
            r[i:i + block] = (a * s).sum(0) / np.sqrt((a * a).sum(0) * (s * s).sum(0) + 1e-30)
        return r, lv
    res["feature_stability"] = {}
    act = np.flatnonzero((T[:B] > 0).mean(0) >= MIN_ACTIVE)
    r, level = stability(T[:B], Ts, act)
    groups = {"temporal slow": act < N_SLOW, "temporal fast": act >= N_SLOW}
    gs_a, gs_s = inputs["Gemma Scope"]
    act_g = np.flatnonzero((gs_a > 0).mean(0) >= MIN_ACTIVE)
    r_g, level_g = stability(gs_a, gs_s, act_g)
    for name, rr, lv in [(k, r[m], level[m]) for k, m in groups.items()] + [("Gemma Scope", r_g, level_g)]:
        q = np.percentile(rr, [10, 25, 50, 75, 90])
        res["feature_stability"][name] = {"features": int(len(rr)), "correlation_percentiles_10_25_50_75_90": q.tolist(), "share_below_0.5": float((rr < 0.5).mean()),
                                          "level_shuffled_over_as_written_median": float(np.median(lv)), "level_ratio_percentiles_10_90": np.percentile(lv, [10, 90]).tolist()}
        say(f"   {name:14s} {len(rr):5d} features | correlation: 10th {q[0]:.2f}, 25th {q[1]:.2f}, median {q[2]:.2f}, 75th {q[3]:.2f}, 90th {q[4]:.2f} | below 0.5: {(rr < 0.5).mean():.1%} "
            f"| mean level shuffled / as written: median {np.median(lv):.2f}, 10th {np.percentile(lv, 10):.2f}, 90th {np.percentile(lv, 90):.2f}")
    rng = np.random.default_rng(SEED)
    a, b = r[groups["temporal slow"]], r[groups["temporal fast"]]
    boot = [np.median(a[rng.integers(0, len(a), len(a))]) - np.median(b[rng.integers(0, len(b), len(b))]) for _ in range(2000)]
    res["feature_stability"]["median correlation, slow minus fast"] = {"difference": float(np.median(a) - np.median(b)), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
    say(f"   median correlation, slow minus fast: {np.median(a) - np.median(b):+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}] (resampling features)")
    pd.DataFrame({"feature": act, "slow": act < N_SLOW, "correlation_written_vs_shuffled": r, "level_shuffled_over_written": level,
                  "active_share": (T[:B][:, act] > 0).mean(0)}).to_csv(f"{OUT}/slow_feature_stability.csv", index=False, float_format="%.4g")
    pd.DataFrame({"key": data.keys, **scores}).to_csv(f"{OUT}/scores_slow.csv", index=False, float_format="%.6g")
    finish("slow", res)


# ---------------------------------------------------------------- part 3: the story path

def unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-12)


def path_measures(W):
    """W: [stories, 20, hidden], centred. Returns per-story step, spread, order ratio, novelty late minus early, return."""
    U = unit(W)
    G = np.einsum("nsh,nth->nst", U, U)                       # cosine of every two parts
    S = G.shape[1]
    step = 1 - np.stack([G[:, t, t + 1] for t in range(S - 1)], 1).mean(1)
    iu = np.triu_indices(S, 1)
    spread = 1 - G[:, iu[0], iu[1]].mean(1)
    cum = np.cumsum(W, 1)
    nov = np.stack([1 - (unit(W[:, t]) * unit(cum[:, t - 1] / t)).sum(-1) for t in range(1, S)], 1)      # part t against the mean of all earlier parts
    late_early = nov[:, S // 2 - 1:].mean(1) - nov[:, :S // 2 - 1].mean(1)                               # parts 11-20 minus parts 2-10
    ret = (unit(W[:, -3:].mean(1)) * unit(W[:, :3].mean(1))).sum(-1)                                     # cosine of the last three parts and the first three
    return {"step": step, "spread": spread, "order ratio": step / np.maximum(spread, 1e-12), "novelty, late minus early": late_early, "return": ret}


def part_path(data):
    sl.LOG[0] = f"{OUT}/log_path.txt"
    open(sl.LOG[0], "w").close()
    say("======== path: the layer-12 activation in 20 equal parts of the story, in order")
    run, B, M, meta = data.run, data.B, data.M, data.meta
    res, scores = {"stories": run.M, "pairs": run.counts, "models": {}}, {}
    win, win_s = data.open("win"), data.open("win_shuf")
    n_tok = meta["n_tokens"].astype(np.int64)

    # check: the token-weighted mean of the 20 parts is the story mean that the first run saved
    dense = np.load(f"{DATA}/cache/litbench/dense.npy", mmap_mode="r")
    pick = np.sort(np.random.default_rng(SEED).choice(M, 2000, replace=False))
    b = np.stack([(np.arange(N_WIN + 1) * n) // N_WIN for n in n_tok[pick]])
    wts = np.diff(b, axis=1) / n_tok[pick][:, None]
    mine = np.einsum("ns,nsh->nh", wts, np.asarray(win[pick], np.float32))
    theirs = np.asarray(dense[run.o[pick]], np.float32)
    cos = (unit(mine) * unit(theirs)).sum(1)
    rel = np.linalg.norm(mine - theirs, axis=1) / np.linalg.norm(theirs, axis=1)
    res["check_mean_of_parts_is_story_mean"] = {"stories": 2000, "cosine_lowest": float(cos.min()), "cosine_median": float(np.median(cos)), "relative_difference_median": float(np.median(rel)),
                                                 "relative_difference_highest": float(rel.max())}
    say(f"check on 2,000 stories: token-weighted mean of the 20 parts against the first run's story mean: cosine median {np.median(cos):.5f}, lowest {cos.min():.5f}; "
        f"relative difference median {np.median(rel):.4f}, highest {rel.max():.4f}")

    # the training stories' mean part and principal directions
    tr_rows = run.tr_rows
    t0 = time.time()
    s1, s2, n = np.zeros(HIDDEN), np.zeros((HIDDEN, HIDDEN)), 0
    for i in range(0, len(tr_rows), 512):
        A = np.asarray(win[tr_rows[i:i + 512]], np.float64).reshape(-1, HIDDEN)
        s1 += A.sum(0); s2 += A.T @ A; n += len(A)
    mu = s1 / n
    cov = s2 / n - np.outer(mu, mu)
    ev, evec = np.linalg.eigh(cov)
    pcs = evec[:, ::-1][:, :N_PC].astype(np.float32)
    res["principal_directions"] = {"n": N_PC, "fitted_on_parts": int(n), "share_of_variance": float(ev[::-1][:N_PC].sum() / ev.sum())}
    say(f"{N_PC} principal directions fitted on {n:,} parts of {len(tr_rows):,} training stories: {ev[::-1][:N_PC].sum() / ev.sum():.1%} of the variance of the parts ({time.time() - t0:.0f}s)")
    mu32 = mu.astype(np.float32)

    # ---- per-story measures, as written and shuffled (parts centred on the training stories' mean part)
    ns = meta["n_tokens_shuf"].astype(np.int64)
    ok = ~(meta["truncated"][:B] | (ns >= 4095)) & (n_tok[:B] >= 200)
    res["left_out"] = {"cut_at_4096_tokens_or_under_200_tokens": int((~ok).sum())}
    names = ["step", "spread", "order ratio", "novelty, late minus early", "return"]
    A, Sh = {k: np.full(B, np.nan) for k in names}, {k: np.full(B, np.nan) for k in names}
    for i in range(0, B, 512):
        for dst, src in [(A, win), (Sh, win_s)]:
            pm = path_measures(np.asarray(src[i:min(i + 512, B)], np.float32) - mu32)
            for k in names:
                dst[k][i:i + 512] = pm[k]
    for d in (A, Sh):
        for k in names:
            d[k][~ok] = np.nan
    say(f"\n-- levels of the path measures (cosine distances between parts, after subtracting the training stories' mean part); {int((~ok).sum())} stories left out (cut at 4,096 tokens or under 200 tokens)")
    Mx = {}
    for k in names:
        describe(data, f"{k}, as written", A[k], res)
        describe(data, f"{k}, shuffled", Sh[k], res)
        Mx[f"{k}, as written minus shuffled"] = A[k] - Sh[k]
        describe(data, f"{k}, as written minus shuffled", Mx[f"{k}, as written minus shuffled"], res)
    relate_all(data, Mx, "path", res)
    save_measures(data, {**{f"{k}, as written": A[k] for k in names}, **{f"{k}, shuffled": Sh[k] for k in names}}, "path")

    # ---- the order-aware probe
    say("\n-- probes trained on the training pairs")
    t0 = time.time()
    Z = np.empty((M, N_WIN, N_PC), np.float32)
    for i in range(0, M, 1024):
        Z[i:i + 1024] = (np.asarray(win[i:i + 1024], np.float32) - mu32) @ pcs
    Zs = np.empty((B, N_WIN, N_PC), np.float32)
    for i in range(0, B, 1024):
        Zs[i:i + 1024] = (np.asarray(win_s[i:i + 1024], np.float32) - mu32) @ pcs
    say(f"parts projected on the {N_PC} directions ({time.time() - t0:.0f}s)")
    original(run, res, scores)
    bnd = np.stack([(np.arange(N_WIN + 1) * n) // N_WIN for n in n_tok])
    wt = (np.diff(bnd, axis=1) / n_tok[:, None]).astype(np.float32)
    fit(run, f"mean in {N_PC} directions", np.einsum("ns,nsk->nk", wt, Z), res, scores)
    aware = fit(run, "order-aware (20 parts in order)", Z.reshape(M, -1).copy(), res, scores)
    rng = np.random.default_rng(SEED)
    Zr = np.stack([Z[i, rng.permutation(N_WIN)] for i in range(M)])
    fit(run, "parts in a random order (trained so)", Zr.reshape(M, -1).copy(), res, scores)        # added: a bag of 20 parts, no order
    say("")
    show_gain(run, res, "order-aware minus the dense mean probe", "order-aware (20 parts in order)", "original dense", scores)
    show_gain(run, res, f"order-aware minus the mean in {N_PC} directions", "order-aware (20 parts in order)", f"mean in {N_PC} directions", scores)
    show_gain(run, res, "order-aware minus the same inputs in a random order (added)", "order-aware (20 parts in order)", "parts in a random order (trained so)", scores)
    show_stack(run, res, "original dense", "order-aware (20 parts in order)", scores)

    te_c, te_r, te_g = run.te.c.to_numpy(), run.te.r.to_numpy(), run.te.group.to_numpy()
    te_rows = run.te_rows
    base_hit = (run.margin(scores["order-aware (20 parts in order)"]) > 0).astype(float)
    accs, drops = [], np.zeros(len(te_c))
    for rep in range(20):
        r2 = np.random.default_rng(SEED + 1 + rep)
        Xp = Z.reshape(M, -1).copy()
        Xp[te_rows] = np.stack([Z[i, r2.permutation(N_WIN)] for i in te_rows]).reshape(len(te_rows), -1)
        s = read_with(aware, Xp)
        mar = s[te_c] - s[te_r]
        accs.append(acc(mar)); drops += (mar > 0).astype(float) - base_hit
    drops /= 20
    ci = cluster_ci(te_g, lambda i: float(drops[i].mean()), n_boot=1000)
    res["order_aware_probe_read_with_parts_in_random_order"] = {"accuracy_mean_of_20_orders": float(np.mean(accs)), "lowest": float(np.min(accs)), "highest": float(np.max(accs)),
                                                                "minus_in_order": float(drops.mean()), "ci95": ci}
    say(f"the order-aware probe read with each test story's parts in a random order (20 random orders): test {np.mean(accs):.3f} (from {np.min(accs):.3f} to {np.max(accs):.3f}) | "
        f"minus in order {drops.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    Xs = Z.reshape(M, -1).copy()
    Xs[:B] = Zs.reshape(B, -1)
    s = read_with(aware, Xs)
    mar = s[te_c] - s[te_r]
    d = (mar > 0).astype(float) - base_hit
    ci = cluster_ci(te_g, lambda i: float(d[i].mean()), n_boot=1000)
    res["order_aware_probe_read_on_sentence_shuffled_text"] = {"accuracy": acc(mar), "minus_as_written": float(d.mean()), "ci95": ci}
    say(f"the order-aware probe read on the sentence-shuffled text of the test stories (added): test {acc(mar):.3f} | minus as written {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    pd.DataFrame({"key": data.keys, **scores}).to_csv(f"{OUT}/scores_path.csv", index=False, float_format="%.6g")
    finish("path", res)


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = [a for a in sys.argv[1:] if a in ("surprise", "slow", "path")] or ["surprise", "slow", "path"]
    sl.LOG[0] = f"{OUT}/log_load.txt"
    open(sl.LOG[0], "w").close()
    data = Data()
    say(f"{data.M} stories, {data.B} read both ways | pairs {data.run.counts}")
    for p in parts:
        t0 = time.time()
        {"surprise": part_surprise, "slow": part_slow, "path": part_path}[p](data)
        say(f"({p}: {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
