"""Steering: what the model writes when a direction is added to its activations.

    .venv/bin/python -I src/litbench_steering_analysis.py

notebooks/litbench_steering_colab.ipynb took the first 128 tokens of 200 test stories and let Gemma 2 2B write the
next 160 tokens, once with no change ("none") and once per direction and size with the direction added to the output
of layer 12 at every position. Each text was then read again WITHOUT the push and scored. This script reads those
scores (data/steering/litbench_L12_steering/texts_*.csv) and reports, for every direction and size, the change
against the unsteered text of the same opening.

Scores of a text (all on the 160 new tokens, read without the push):
  probe_new    the dense quality probe on the mean activation at layer 12
  cue_review   a second probe, at layer 20, on the last token of "Review: I thought this story was" placed after it
  log_prob     the model's own log-probability per new token (a drop = text the model finds unlikely = falling apart)
  text counts  quote marks, line breaks, sentence length, repeated 4-word runs, share of different words
  themes       the mean SAE activation of each theme's features

Both probes belong to the same model that wrote the text. No person and no other model judged these texts.

Parts:
  check        rows per condition; this script's numbers against the notebook's own summary
  effects      change against the unsteered text, in units of the spread between unsteered texts (1 = one SD),
               with a 95% interval from resampling writing prompts
  dose         slope of the change on the size of the push, for small pushes, per direction
  usable       the largest push in each sign whose text is still as likely as text pushed in a random direction
  themes       does pushing a theme raise that theme's own features, and the others?
  text         what changes in the text itself
  human        the authors' own continuations: winners against losers, and against the model's unsteered text
  examples     the same opening continued under a few pushes (model-written text only)

Writes results/litbench_steering/: effects.csv, analysis.json, analysis_log.txt, examples.md.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SEED, cluster_ci  # noqa: E402

DATA, RES = os.environ.get("CS230_DATA", "data"), os.environ.get("CS230_RESULTS", "results")
SRC, OUT = f"{DATA}/steering/litbench_L12_steering", f"{RES}/litbench_steering"
JUDGES = ["probe_new", "cue_review"]
COUNTS = ["quote_marks_per_100_words", "line_breaks_per_100_words", "words_per_sentence", "repeated_4_word_runs", "different_words_share", "words"]
SMALL = 0.1          # "small pushes" for the slope
LOG = f"{OUT}/analysis_log.txt"


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(LOG, "a").write(msg + "\n")


def ci(groups, values):
    values = np.asarray(values, float)
    return cluster_ci(groups, lambda i: float(values[i].mean()))


def main():
    os.makedirs(OUT, exist_ok=True)
    open(LOG, "w").close()
    csv.field_size_limit(10 ** 9)
    files = sorted(glob.glob(f"{SRC}/texts_*.csv"))
    assert files, f"no texts_*.csv in {SRC}"
    A = pd.concat([pd.read_csv(p, keep_default_na=False, dtype={"key": str}) for p in files], ignore_index=True)
    themes = [c for c in A.columns if c.startswith("theme: ")]
    num = JUDGES + ["log_prob_per_token", "activation_size"] + themes + COUNTS
    A[num] = A[num].apply(pd.to_numeric)
    note = json.load(open(f"{SRC}/summary.json"))
    res = {"files": len(files), "rows": int(len(A)), "openings": int(A.key.nunique()), "gpu": note.get("gpu"),
           "typical_activation_length": note.get("typical_activation_length"), "notebook_checks": {"stored_activation_check": note.get("stored_activation_check"),
                                                                                                    "failed_files": note.get("failed_files")}}

    # ---- check
    per = A.groupby(["direction", "scale"]).key.nunique()
    keys = sorted(A.key.unique())
    base = A[A.direction == "none"].drop_duplicates("key").set_index("key").reindex(keys)
    groups = base.group.to_numpy()
    sd = base[num].std()
    res["check"] = {"conditions": int(len(per)), "every_condition_has_every_opening": bool((per == len(keys)).all()),
                    "duplicate_rows": int(A.duplicated(["key", "direction", "scale"]).sum()),
                    "writing_prompts": int(len(set(groups))), "winners": int((base.role == "winner").sum()), "losers": int((base.role == "loser").sum()),
                    "empty_texts_outside_human": int(((A.text.str.len() == 0) & (A.direction != "human")).sum())}
    say(f"{len(A)} rows, {len(keys)} openings from {res['check']['writing_prompts']} writing prompts, {len(per)} conditions | check: {res['check']}")
    say(f"unsteered text: SD between openings: probe_new {sd['probe_new']:.3f}, cue_review {sd['cue_review']:.3f} | log-probability per token {base.log_prob_per_token.mean():.3f}"
        f" | activation length {base.activation_size.mean():.1f}")

    # ---- effects: steered minus unsteered, same opening
    rows, D = [], {}
    for (d, c), g in A[A.direction != "none"].groupby(["direction", "scale"], sort=False):
        diff = g.drop_duplicates("key").set_index("key").reindex(keys)[num] - base[num]
        D[(d, c)] = diff
        r = {"direction": d, "scale": c}
        for k in JUDGES:
            z = (diff[k] / sd[k]).to_numpy()
            lo, hi = ci(groups, z)
            r.update({k: float(z.mean()), f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_share_of_openings_up": float((z > 0).mean())})
        z = diff.log_prob_per_token.to_numpy()
        lo, hi = ci(groups, z)
        r.update({"log_prob": float(z.mean()), "log_prob_lo": lo, "log_prob_hi": hi})
        for k in COUNTS + themes + ["activation_size"]:
            r[k] = float(diff[k].mean())
        rows.append(r)
    E = pd.DataFrame(rows)
    E.to_csv(f"{OUT}/effects.csv", index=False)

    # this script against the notebook's own table
    T = pd.DataFrame(note["table"]).set_index(["direction", "scale"])
    mine = E.set_index(["direction", "scale"]).reindex(T.index)
    gap = float(np.nanmax(np.abs(mine[JUDGES].to_numpy() - T[JUDGES].to_numpy())))
    res["check"]["largest_gap_to_the_notebook_summary"] = gap
    say(f"largest gap between this table and the notebook's own summary: {gap:.2e}")

    say("\n== change against the unsteered text (probes in SD of unsteered texts; [95% interval]) ==")
    say(f"{'direction':<34}{'push':>6}  {'probe_new':>24}  {'cue_review':>24}  {'log-prob':>22}  {'up':>5}")
    for r in rows:
        say(f"{r['direction']:<34}{r['scale']:>6}  {r['probe_new']:>+7.2f} [{r['probe_new_lo']:+.2f}, {r['probe_new_hi']:+.2f}]"
            f"  {r['cue_review']:>+7.2f} [{r['cue_review_lo']:+.2f}, {r['cue_review_hi']:+.2f}]"
            f"  {r['log_prob']:>+6.2f} [{r['log_prob_lo']:+.2f}, {r['log_prob_hi']:+.2f}]  {r['probe_new_share_of_openings_up']:>5.0%}")
    res["effects"] = rows

    # ---- dose: slope on the size of the push, small pushes only (per opening, then averaged)
    steer = [d for d in E.direction.unique() if d not in ("human", "prompt_good", "prompt_bad")]
    say(f"\n== slope: change in SD per unit of push, pushes of size at most {SMALL} (0.1 = a tenth of the typical activation length) ==")
    res["slope"] = {}
    for d in steer:
        cs = np.array(sorted(c for (dd, c) in D if dd == d and abs(c) <= SMALL))
        out = {}
        for k in JUDGES:
            Y = np.stack([(D[(d, c)][k] / sd[k]).to_numpy() for c in cs], 1)          # openings x sizes
            b = Y @ cs / (cs @ cs)                                                     # least squares through 0, per opening
            lo, hi = ci(groups, b)
            out[k] = {"slope": float(b.mean()), "ci": [lo, hi]}
        res["slope"][d] = out
        say(f"{d:<34} probe_new {out['probe_new']['slope']:>+6.2f} [{out['probe_new']['ci'][0]:+.2f}, {out['probe_new']['ci'][1]:+.2f}]"
            f"   cue_review {out['cue_review']['slope']:>+6.2f} [{out['cue_review']['ci'][0]:+.2f}, {out['cue_review']['ci'][1]:+.2f}]")

    # ---- usable range: the text must stay as likely as under a random push of the same size
    rnd = [d for d in steer if d.startswith("random")]
    say("\n== largest push whose text is still about as likely as under a random push of the same size (log-prob drop at most 0.05 more) ==")
    res["usable"] = {}
    for d in [x for x in steer if x not in rnd]:
        out = {}
        for sign in (-1, 1):
            best = None
            for c in sorted((c for (dd, c) in D if dd == d and np.sign(c) == sign), key=abs):
                ref = np.mean([D[(r, c)].log_prob_per_token.mean() for r in rnd])
                if D[(d, c)].log_prob_per_token.mean() >= ref - 0.05:
                    best = c
                else:
                    break
            if best is not None:
                r = E[(E.direction == d) & (E.scale == best)].iloc[0]
                out["down" if sign < 0 else "up"] = {"push": float(best), "probe_new": float(r.probe_new), "cue_review": float(r.cue_review), "log_prob": float(r.log_prob)}
        res["usable"][d] = out
        say(f"{d:<34}" + "   ".join(f"{k}: push {v['push']:+.2f} -> probe_new {v['probe_new']:+.2f}, cue_review {v['cue_review']:+.2f} (log-prob {v['log_prob']:+.2f})" for k, v in out.items()))

    # ---- the instruction instead of the push
    say("\n== a sentence before the opening instead of a push ==")
    res["prompts"] = {}
    for d in ("prompt_good", "prompt_bad"):
        r = E[E.direction == d].iloc[0]
        res["prompts"][d] = {k: float(r[k]) for k in ["probe_new", "probe_new_lo", "probe_new_hi", "cue_review", "cue_review_lo", "cue_review_hi", "log_prob"]}
        say(f"{d:<14} probe_new {r.probe_new:+.2f} [{r.probe_new_lo:+.2f}, {r.probe_new_hi:+.2f}]   cue_review {r.cue_review:+.2f} [{r.cue_review_lo:+.2f}, {r.cue_review_hi:+.2f}]")
    z = ((D[("prompt_good", 0.0)] - D[("prompt_bad", 0.0)])[JUDGES] / sd[JUDGES])
    res["prompts"]["good_minus_bad"] = {k: {"mean": float(z[k].mean()), "ci": ci(groups, z[k].to_numpy())} for k in JUDGES}
    say("good minus bad:", {k: (round(v["mean"], 3), [round(x, 3) for x in v["ci"]]) for k, v in res["prompts"]["good_minus_bad"].items()})

    # ---- themes: own features against the other themes' features
    say("\n== pushing a theme: change in each theme's SAE features in the new text, in SD of unsteered texts (rows: pushed theme) ==")
    res["themes"] = {}
    for c in (0.1, 0.2, -0.2):
        say(f"push {c:+.1f}: " + " | ".join(t.replace("theme: ", "")[:22] for t in themes))
        res["themes"][str(c)] = {}
        for t in themes:
            if (t, c) not in D:
                continue
            v = {u: float(D[(t, c)][u].mean() / sd[u]) for u in themes}
            res["themes"][str(c)][t] = v
            say(f"  {t.replace('theme: ', ''):<26}" + "  ".join(f"{v[u]:>+7.2f}" for u in themes))

    say("\n== pushing a quality direction: change in each theme's SAE features in the new text, in SD of unsteered texts ==")
    say(f"{'':<26}" + " | ".join(t.replace("theme: ", "")[:22] for t in themes))
    res["themes_under_quality_directions"] = {}
    for d in ("probe", "mean_difference", "sae_probe", "random 1", "random 2"):
        for c in (-0.2, 0.2):
            v = {u: float(D[(d, c)][u].mean() / sd[u]) for u in themes}
            res["themes_under_quality_directions"][f"{d} {c:+.1f}"] = v
            say(f"  {d + f' {c:+.1f}':<24}" + "  ".join(f"{v[u]:>+7.2f}" for u in themes))

    # ---- the text itself
    say("\n== what changes in the text (raw units; unsteered mean first) ==")
    say(f"{'':<40}" + "".join(f"{k[:16]:>18}" for k in COUNTS))
    say(f"{'unsteered':<40}" + "".join(f"{base[k].mean():>18.2f}" for k in COUNTS))
    hb = A[A.direction == "human"].drop_duplicates("key").set_index("key").reindex(keys)
    say(f"{'the authors (same openings)':<40}" + "".join(f"{hb[k].mean():>18.2f}" for k in COUNTS))
    res["text"] = {"unsteered": {k: float(base[k].mean()) for k in COUNTS}, "authors": {k: float(hb[k].mean()) for k in COUNTS}, "change": {}}
    for d in steer:
        for c in (-0.2, 0.2):
            if (d, c) in D:
                v = {k: float(D[(d, c)][k].mean()) for k in COUNTS}
                res["text"]["change"][f"{d} {c:+.1f}"] = v
                say(f"{d + f' {c:+.1f}':<40}" + "".join(f"{v[k]:>+18.2f}" for k in COUNTS))

    # ---- the authors' own continuations
    say("\n== the authors' own continuations of the same openings ==")
    w, l = (base.role == "winner").to_numpy(), (base.role == "loser").to_numpy()
    res["human"] = {}
    for k in JUDGES + ["log_prob_per_token"]:
        s = 1.0 if k == "log_prob_per_token" else sd[k]
        h, u = hb[k].to_numpy() / s, base[k].to_numpy() / s
        stat = lambda v: (lambda i: float(v[i][w[i]].mean() - v[i][l[i]].mean()))
        res["human"][k] = {"authors_minus_unsteered": float((h - u).mean()), "authors_minus_unsteered_ci": ci(groups, h - u),
                           "authors_winner_minus_loser": float(h[w].mean() - h[l].mean()), "authors_winner_minus_loser_ci": cluster_ci(groups, stat(h)),
                           "unsteered_winner_minus_loser": float(u[w].mean() - u[l].mean()), "unsteered_winner_minus_loser_ci": cluster_ci(groups, stat(u))}
        r = res["human"][k]
        say(f"{k:<20} authors minus the model's unsteered text {r['authors_minus_unsteered']:+.2f} {[round(x, 2) for x in r['authors_minus_unsteered_ci']]}"
            f" | winners minus losers: authors {r['authors_winner_minus_loser']:+.2f} {[round(x, 2) for x in r['authors_winner_minus_loser_ci']]},"
            f" model's unsteered text after their openings {r['unsteered_winner_minus_loser']:+.2f} {[round(x, 2) for x in r['unsteered_winner_minus_loser_ci']]}")

    # ---- does the push help losers' openings more than winners'?
    say("\n== the probe push by whose opening it is (probe_new, SD) ==")
    res["by_role"] = {}
    for c in (-0.2, -0.1, 0.1, 0.2):
        z = (D[("probe", c)].probe_new / sd.probe_new).to_numpy()
        res["by_role"][str(c)] = {"winner": float(z[w].mean()), "loser": float(z[l].mean())}
        say(f"push {c:+.1f}: winners' openings {z[w].mean():+.2f}, losers' openings {z[l].mean():+.2f}")

    # ---- examples: one opening under a few pushes (only text the model wrote)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(keys, 6, replace=False)
    show = [("none", 0.0), ("probe", -0.2), ("probe", 0.2), ("mean_difference", -0.2), ("mean_difference", 0.2),
            ("theme: Language errors", 0.2), ("theme: Dialogue scenes", 0.2), ("theme: Stakes and turns", 0.2), ("random 1", 0.2)]
    AX = A.set_index(["key", "direction", "scale"])
    with open(f"{OUT}/examples.md", "w") as f:
        f.write("# Steered continuations\n\nEach block: one opening (not shown; it is an author's text), then what the model wrote after it under each push. "
                "The scores are for the new text, read without the push, in SD of unsteered texts.\n")
        for k in pick:
            f.write(f"\n## opening {k[:8]} ({base.role[k]}'s story)\n")
            for d, c in show:
                r = AX.loc[(k, d, c)]
                r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
                z = (r.probe_new - base.probe_new[k]) / sd.probe_new
                text = " ".join(str(r.text).split())
                f.write(f"\n**{d} {c:+.1f}** (probe_new {z:+.2f} against unsteered, log-prob {r.log_prob_per_token:.2f})\n\n> {text}\n")
    say(f"\nwrote {OUT}/effects.csv, analysis.json, analysis_log.txt, examples.md")
    json.dump(res, open(f"{OUT}/analysis.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
