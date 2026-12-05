"""Does the probe predict Engagement beyond what story length and source already predict?

Human stories are longer and rated higher than system stories, and the ten systems differ from
each other too. A probe could score well just by recognising who wrote a story or how long it is.
This control removes that route:

  baseline   Engagement predicted from the story's source (Human or one of ten systems) and its
             length (log word count and its square), by least squares on the training rows.
  leftover   Engagement minus the baseline. For held-out stories the baseline comes from the
             training rows, so the leftover is out-of-sample too.

Probes (ridge regression, strength chosen by inner 4-fold cross-validation grouped by prompt):
  uncontrolled       trained on Engagement itself, as before
  on leftover        trained on the leftover
  on leftover, strict  the same, after also removing from every feature the part that source and
                     length predict, so the probe cannot use them even indirectly

Inputs: "sae" is log1p of mean- and max-pooled SAE features that fire in at least 5% of training
stories; "dense" is the mean raw layer-12 activation. Scores are 5-fold cross-validation over all
96 prompts and, separately, train -> test on the fixed split. Intervals resample prompts.

The ceiling is the best Spearman any model could reach on the leftover, given rater noise: the
unpredictable part of a 3-rater mean (rater leniency and noise, estimated as in noise_ceiling.py)
is the same before and after subtracting the baseline, so
  ceiling = sqrt(1 - unpredictable variance / variance of the leftover).

Also refits the Lasso on the leftover (train -> validation -> test) to see which Engagement
features survive. Writes results/hanna_control.csv and results/hanna_control_features.csv.
Run from the project root:  PYTHONPATH=src .venv/bin/python src/probe_control.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import lasso_path
from sklearn.model_selection import GroupKFold

from common import cluster_ci, load_hanna, ridge_all, spearman
from probe_nonlinear import prep

CRIT = "Engagement"
d = load_hanna()
F = np.load("data/features/hanna_L12_16k.npz")
pos = pd.Series(np.arange(len(F["story_id"])), index=F["story_id"]).loc[d["Story ID"]].to_numpy()
n_sae = F["mean"].shape[1]
SAE = np.hstack([np.log1p(F["mean"][pos]), np.log1p(F["max"][pos])]).astype(np.float64)
INPUTS = {"sae": (SAE, True), "dense": (F["dense_mean"][pos].astype(np.float64), False)}
y, groups, human = d[CRIT].to_numpy(), d.Prompt.to_numpy(), d.is_human.to_numpy()
source = d.Model.to_numpy()
lw = d.log_words.to_numpy()
Z = np.column_stack([pd.get_dummies(d.Model).to_numpy(float), lw - lw.mean(), (lw - lw.mean()) ** 2])


def baseline(fit_rows):
    """Source + length prediction for every story, fitted on `fit_rows` only."""
    return Z @ np.linalg.lstsq(Z[fit_rows], y[fit_rows], rcond=None)[0]


def ridge(K, target_of, tr, te):
    """Ridge predictions for `te`; `target_of(rows)` gives the target for all stories using only `rows` to fit it."""
    pred, alphas = ridge_all(K, target_of(tr), tr, te)
    inner, truth = np.zeros((len(tr), len(alphas))), np.zeros(len(tr))
    for itr, iva in GroupKFold(4).split(tr, groups=groups[tr]):
        t = target_of(tr[itr])
        inner[iva], truth[iva] = ridge_all(K, t, tr[itr], tr[iva], alphas)[0], t[tr[iva]]
    j = int(np.nanargmax([spearman(inner[:, k], truth) for k in range(len(alphas))]))
    return pred[:, j]


def one_split(tr, te):
    """Baseline and probe predictions on `te`."""
    out = {"baseline": baseline(tr)[te]}
    raw, left = (lambda rows: y), (lambda rows: y - baseline(rows))
    for name, (X, sae) in INPUTS.items():
        Xs = prep(X, tr, sae)
        Xstrict = Xs - Z @ np.linalg.lstsq(Z[tr], Xs[tr], rcond=None)[0]
        out[f"{name}_uncontrolled"] = ridge(Xs @ Xs.T, raw, tr, te)
        out[f"{name}_leftover"] = ridge(Xs @ Xs.T, left, tr, te)
        out[f"{name}_leftover_strict"] = ridge(Xstrict @ Xstrict.T, left, tr, te)
    return out


# ---- predictions: cross-validation over all prompts, and the fixed train -> test split
cv = {}
for k, (tr, te) in enumerate(GroupKFold(5).split(y, groups=groups)):
    for name, p in one_split(tr, te).items():
        cv.setdefault(name, np.zeros(len(y)))[te] = p
    print(f"cv fold {k + 1}/5 done", flush=True)
tr0, te0 = np.flatnonzero(d.split.to_numpy() == "train"), np.flatnonzero(d.split.to_numpy() == "test")
test = one_split(tr0, te0)
print("test split done", flush=True)

# ---- the part of a 3-rater mean that no model can predict (same method as noise_ceiling.py)
raw = pd.read_csv("data/hanna/annotations.csv")
s_idx = pd.Series(np.arange(len(d)), index=d["Story ID"]).loc[raw["Story ID"]].to_numpy()
w_codes, workers = pd.factorize(raw["Worker ID"])


def unpredictable(mask, iters=500):
    """Per story: variance of the mean leniency term is taken later; returns (mean leniency, noise variance)."""
    rows = mask[s_idx]
    si, wi, r = s_idx[rows], w_codes[rows], raw[CRIT].to_numpy(float)[rows]
    ns, nw = len(d), len(workers)
    cnt_s, cnt_w = np.bincount(si, minlength=ns), np.bincount(wi, minlength=nw)
    used, w = cnt_w > 0, np.zeros(nw)
    for _ in range(iters):
        s = np.bincount(si, r - w[wi], minlength=ns) / np.maximum(cnt_s, 1)
        w_new = np.bincount(wi, r - s[si], minlength=nw) / np.maximum(cnt_w, 1)
        w_new[used] -= w_new[used].mean()
        done = np.abs(w_new - w).max() < 1e-10
        w = w_new
        if done:
            break
    resid = r - s[si] - w[wi]
    dof = (len(r) - (cnt_s > 0).sum() - used.sum() + 1) / len(r)
    return np.bincount(si, w[wi], minlength=ns) / 3, np.bincount(si, resid ** 2, minlength=ns) / 3 / dof


VIEWS = {"all": np.ones(len(d), bool), "system": ~human, "human": human}
NOISE = {v: unpredictable(m) for v, m in VIEWS.items()}

# ---- scores
rows = []


def add(ev, view, model, what, idx, stat, n_boot=2000):
    ci = cluster_ci(groups[idx], lambda i: stat(idx[i]), n_boot=n_boot)
    rows.append(dict(eval=ev, view=view, model=model, measure=what, n=len(idx), value=round(stat(idx), 3),
                     ci_low=round(ci[0], 3), ci_high=round(ci[1], 3)))


for ev, P, base_rows in [("cv_96_prompts", cv, np.arange(len(y))), ("test_15_prompts", test, te0)]:
    full = lambda name: (P[name] if ev == "cv_96_prompts" else pd.Series(P[name], index=te0).reindex(range(len(y))).to_numpy())
    b = full("baseline")
    left = y - b
    for view, mask in VIEWS.items():
        idx = base_rows[mask[base_rows]]
        add(ev, view, "baseline (source + length)", "spearman with Engagement", idx, lambda i: spearman(b[i], y[i]))
        lean, noise = NOISE[view]
        add(ev, view, "ceiling on leftover", "best possible spearman",
            idx, lambda i: float(np.sqrt(max(1 - (lean[i].var(ddof=1) + noise[i].mean() / 3) / left[i].var(ddof=1), 0.0))), n_boot=1000)
        for name in INPUTS:
            u, l, s = full(f"{name}_uncontrolled"), full(f"{name}_leftover"), full(f"{name}_leftover_strict")
            add(ev, view, f"{name} uncontrolled", "spearman with Engagement", idx, lambda i: spearman(u[i], y[i]))
            add(ev, view, f"{name} baseline + probe on leftover", "spearman with Engagement", idx, lambda i: spearman(b[i] + l[i], y[i]))
            add(ev, view, f"{name} baseline + probe on leftover", "gain over baseline", idx,
                lambda i: spearman(b[i] + l[i], y[i]) - spearman(b[i], y[i]))
            add(ev, view, f"{name} uncontrolled", "spearman with leftover", idx, lambda i: spearman(u[i], left[i]))
            add(ev, view, f"{name} on leftover", "spearman with leftover", idx, lambda i: spearman(l[i], left[i]))
            add(ev, view, f"{name} on leftover, strict", "spearman with leftover", idx, lambda i: spearman(s[i], left[i]))
    if ev == "cv_96_prompts":
        # Within one system at a time: no source information is left to exploit.
        systems = [m for m in np.unique(source) if m != "Human"]

        def within(pred):
            return lambda i: float(np.nanmean([spearman(pred[i][source[i] == m], y[i][source[i] == m]) for m in systems]))

        sysrows = np.flatnonzero(~human)
        add(ev, "system", "length (word count)", "mean spearman within each system", sysrows, within(d.words.to_numpy()), n_boot=1000)
        for name in INPUTS:
            add(ev, "system", f"{name} uncontrolled", "mean spearman within each system", sysrows, within(cv[f"{name}_uncontrolled"]), n_boot=1000)

out = pd.DataFrame(rows)
out.to_csv("results/hanna_control.csv", index=False)
with pd.option_context("display.width", 220, "display.max_rows", 500):
    print(out.to_string(index=False))

# ---- which Engagement features survive? Lasso on the leftover, train -> validation -> test.
va0 = np.flatnonzero(d.split.to_numpy() == "val")
left0 = y - baseline(tr0)
keep = (SAE[tr0].std(0) > 0) & ((SAE[tr0] > 0).mean(0) >= 0.01)      # the milestone Lasso's 1% filter
mu, sd = SAE[tr0][:, keep].mean(0), SAE[tr0][:, keep].std(0)
std = lambda idx: (SAE[idx][:, keep] - mu) / sd
alphas, coefs, _ = lasso_path(std(tr0), left0[tr0] - left0[tr0].mean(), eps=1e-2, n_alphas=25, max_iter=5000)
val = [spearman(std(va0) @ coefs[:, j], left0[va0]) for j in range(len(alphas))]
j = int(np.nanargmax(val))
names = np.array([f"mean-{i}" for i in range(n_sae)] + [f"max-{i}" for i in range(n_sae)])[keep]
new = pd.Series(coefs[:, j], index=names)
old = pd.read_csv("results/hanna_engagement_features.csv")
old["key"] = old.pooling + "-" + old.feature.astype(str)
old["rank"] = np.arange(1, len(old) + 1)
old["weight_on_leftover"] = old.key.map(new).fillna(0.0).to_numpy()
old["survives"] = (np.sign(old.weight_on_leftover) == np.sign(old.weight)) & (old.weight_on_leftover != 0)
old.drop(columns="neuronpedia").to_csv("results/hanna_control_features.csv", index=False)
print(f"\nLasso on leftover: {int((new != 0).sum())} nonzero features, validation spearman {val[j]:.3f}, "
      f"test spearman with leftover {spearman(std(te0) @ coefs[:, j], left0[te0]):.3f}")
print(f"of the original {len(old)} features, {int(old.survives.sum())} keep a weight of the same sign; of the top 30, {int(old.survives[:30].sum())}")
print(old.head(30)[["rank", "key", "weight", "weight_on_leftover", "survives"]].to_string(index=False))
top_new = new[new != 0].reindex(new[new != 0].abs().sort_values(ascending=False).index).head(15)
print("largest weights on the leftover:\n", top_new.round(4).to_string())

# ---- check: with ratings shuffled across stories, the probe on the leftover should score about 0
y = np.random.default_rng(230).permutation(y)
null, null_base = np.zeros(len(y)), np.zeros(len(y))
for tr, te in GroupKFold(5).split(y, groups=groups):
    Xs = prep(SAE, tr, True)
    null[te], null_base[te] = ridge(Xs @ Xs.T, lambda rows: y - baseline(rows), tr, te), baseline(tr)[te]
print(f"\nshuffled-rating check, sae on leftover (cv): spearman with leftover {spearman(null, y - null_base):.3f}")
