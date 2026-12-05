"""How well could any model predict the mean of three HANNA ratings, given how noisy the ratings are?

HANNA's ratings come mostly from three workers with very different leniency (on Coherence
one averages 4.4, another 2.0), and different stories get different worker sets. A one-way ICC
treats leniency as disagreement about stories and badly understates reliability (the probe
beat it), so this fits rating = story + worker + noise by alternating means.

For the 3-rater mean of story i, the part no model can predict is
  (mean leniency of its three workers) + (average of three noise terms),
so within a set of stories
  reliability = 1 - [var(mean leniency) + noise_var / 3] / var(3-rater mean)
and the ceiling, the correlation a model that knew the true story scores would reach,
is about sqrt(reliability). Worker effects are fitted separately for each set of stories;
the interval resamples prompts with those effects held fixed. Writes results/hanna_noise_ceiling.csv.
"""
import numpy as np
import pandas as pd

from common import HANNA_CRITERIA as C, cluster_ci

raw = pd.read_csv("data/hanna/annotations.csv")
stories = raw.drop_duplicates("Story ID")[["Story ID", "Prompt", "Model"]].reset_index(drop=True)
s_idx = pd.Series(np.arange(len(stories)), index=stories["Story ID"]).loc[raw["Story ID"]].to_numpy()
w_codes, workers = pd.factorize(raw["Worker ID"])
VIEWS = {"all": np.ones(len(stories), bool), "system": (stories.Model != "Human").to_numpy(), "human": (stories.Model == "Human").to_numpy()}
G = stories.Prompt.to_numpy()


def fit(y, rows, iters=500):
    """Least-squares story and worker effects on the given rating rows only.

    Returns, per story (0 outside `rows`), the mean leniency of its three workers and its noise
    variance. Fitting each view separately matters: workers' leniency differs between machine
    and human stories (one averages 1.9 on machine Engagement and 4.3 on human).
    """
    si, wi, y = s_idx[rows], w_codes[rows], y[rows]
    ns, nw = len(stories), len(workers)
    cnt_s, cnt_w = np.bincount(si, minlength=ns), np.bincount(wi, minlength=nw)
    used_w = cnt_w > 0
    w = np.zeros(nw)
    for _ in range(iters):
        s = np.bincount(si, y - w[wi], minlength=ns) / np.maximum(cnt_s, 1)
        w_new = np.bincount(wi, y - s[si], minlength=nw) / np.maximum(cnt_w, 1)
        w_new[used_w] -= w_new[used_w].mean()
        if np.abs(w_new - w).max() < 1e-10:
            w = w_new
            break
        w = w_new
    resid = y - s[si] - w[wi]
    dof = (len(y) - (cnt_s > 0).sum() - used_w.sum() + 1) / len(y)
    noise = np.bincount(si, resid ** 2, minlength=ns) / 3 / dof
    lean = np.bincount(si, w[wi], minlength=ns) / 3
    return lean, noise


rows = []
for c in C:
    y = raw[c].to_numpy(float)
    mean3 = np.bincount(s_idx, y) / 3
    for view, mask in VIEWS.items():
        idx = np.flatnonzero(mask)
        lean3, noise_var = fit(y, mask[s_idx])

        def ceiling(i):
            rel = 1 - (lean3[i].var(ddof=1) + noise_var[i].mean() / 3) / mean3[i].var(ddof=1)
            return float(np.sqrt(max(rel, 0.0)))

        ci = cluster_ci(G[idx], lambda j: ceiling(idx[j]), n_boot=1000)
        rows.append(dict(criterion=c, view=view, n=len(idx), ceiling=round(ceiling(idx), 3),
                         ceiling_low=round(ci[0], 3), ceiling_high=round(ci[1], 3),
                         share_leniency=round(lean3[idx].var(ddof=1) / mean3[idx].var(ddof=1), 2),
                         share_noise=round(noise_var[idx].mean() / 3 / mean3[idx].var(ddof=1), 2)))

out = pd.DataFrame(rows)
res = pd.concat([pd.read_csv("results/hanna_probe.csv"), pd.read_csv("results/hanna_baselines.csv")])
cv = res[res["eval"] == "cv_96_prompts"].pivot_table(index=["criterion", "view"], columns="model", values="spearman")
out = out.join(cv[["sae_probe", "dense_probe", "length"]], on=["criterion", "view"])
out["sae_share_of_ceiling"] = (out.sae_probe / out.ceiling).round(2)
out.to_csv("results/hanna_noise_ceiling.csv", index=False)
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(out.to_string(index=False))
