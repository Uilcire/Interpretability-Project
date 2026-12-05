"""What the steering notebook needs from the results so far, gathered into two small files.

    PYTHONPATH=src .venv/bin/python src/litbench_steering_inputs.py

Writes results/litbench_steering/inputs.npz and inputs.json:
  - the dense probe at layer 12 (weights, mean, SD of the story mean; trained on every training pair in the first run).
    It is both a direction to steer along (weights / SD) and the judge of the text the steered model writes.
  - the mean of (winner minus loser) over the training pairs, as a second direction
  - a probe on the review cue's last token at layer 20 (fitted here on the pairs of the ask run), as a second judge
  - for the 100 SAE features with the largest probe weights: feature number and weight / SD (the notebook turns them
    into a direction with the SAE's decoder), and the features of each named theme
  - six test stories with their stored activations, so the notebook can check that it reads stories the same way
  - 100 test pairs (200 stories) whose openings the model will continue; only keys and row numbers, no text
"""
import json
import os

import numpy as np
import pandas as pd

import litbench_story_level as SL
from common import SEED
from litbench_story_level import Run, fit
from probe_litbench import CACHE, RES, acc, load_pairs

OUT = f"{RES}/litbench_steering"
N_PAIRS, MIN_TOKENS, MAX_TOKENS, N_REFERENCE = 100, 450, 3000, 6
THEMES = ["Language errors", "Dialogue scenes", "Concrete physical detail", "Stakes and turns"]


def main():
    os.makedirs(OUT, exist_ok=True)
    SL.LOG[0] = f"{OUT}/log_inputs.txt"
    open(SL.LOG[0], "w").close()
    P, S, _ = load_pairs()
    dense = np.load(f"{CACHE}/dense.npy", mmap_mode="r")
    n_tok = np.load(f"{CACHE}/n_tokens.npy")
    D = np.asarray(dense, np.float32)
    te, tr = P[P.split == "test"], P[P.split == "train"]
    tr_rows = np.union1d(tr.c, tr.r)

    # ---- judge 1 and direction 1: the first run's dense probe
    W = np.load(f"{RES}/litbench_probe/weights_dense.npz")
    w, mu, sd = W["w"].astype(np.float64), W["mu"].astype(np.float64), W["sd"].astype(np.float64)
    score = (((D - mu.astype(np.float32)) / sd.astype(np.float32)) @ w.astype(np.float32)).astype(np.float64)
    a = acc(score[te.c.to_numpy()] - score[te.r.to_numpy()])
    SL.say(f"dense probe, layer 12: test accuracy {a:.3f} on {len(te)} pairs (the first run reported 0.732)")
    assert abs(a - 0.732) < 0.003, "the stored dense probe does not give the stored accuracy"
    d_probe = w / sd
    d_mean = (D[tr.c.to_numpy()] - D[tr.r.to_numpy()]).mean(0).astype(np.float64)
    unit = lambda v: v / np.linalg.norm(v)
    dirs = {"probe": unit(d_probe), "mean_difference": unit(d_mean)}
    info = {"directions": {}}
    for name, u in dirs.items():
        p = D @ u.astype(np.float32)
        gap = p[te.c.to_numpy()] - p[te.r.to_numpy()]
        info["directions"][name] = {"sd_between_training_stories": float(p[tr_rows].std()), "mean_winner_minus_loser_test": float(gap.mean()),
                                    "test_accuracy_of_the_projection": acc(gap)}
        SL.say(f"direction {name}: SD of the story mean along it {p[tr_rows].std():.3f} | winner minus loser {gap.mean():+.3f} | "
               f"accuracy of the projection alone {acc(gap):.3f}")
    info["cosine_probe_vs_mean_difference"] = float(dirs["probe"] @ dirs["mean_difference"])
    info["score_sd_between_test_stories"] = float(score[np.union1d(te.c, te.r)].std())
    SL.say(f"cosine between the two directions: {info['cosine_probe_vs_mean_difference']:+.3f} | SD of the probe score between test stories: {info['score_sd_between_test_stories']:.3f}")

    # ---- judge 2: the review cue's last token at layer 20
    keys = open(f"{SL.ACACHE}/keys.txt").read().split()
    run = Run(keys, P, S)
    meta = json.load(open(f"{SL.ACACHE}/meta.json"))
    R = np.load(f"{SL.ACACHE}/review_last.npy", mmap_mode="r")
    X = np.asarray(R[:, 1, :], np.float32)                                  # index 1 = the later layer
    raw = X.copy()
    res, sc = {"models": {}}, {}
    cue = fit(run, "review cue's last token, later layer", X, res, sc)
    ca = res["models"]["review cue's last token, later layer"]["test"]["accuracy"]
    assert abs(ca - 0.720) < 0.003, f"the review-cue probe gives {ca:.3f}, the story-level analysis gave 0.720"
    info["review_cue"] = {"layers": meta, "test_accuracy": ca, "score_sd_between_test_stories": float(sc["review cue's last token, later layer"][run.te_rows].std()),
                          "text": "\n\n---\n\nReview: I thought this story was"}

    # ---- SAE features: the 100 largest probe weights, and the themes
    Wf = np.load(f"{RES}/litbench_probe/weights_sae_mean.npz")
    top = np.argsort(-np.abs(Wf["w"]))[:100]
    info["sae_probe_features"] = {"feature": Wf["keep"][top].tolist(), "weight_over_sd": (Wf["w"][top] / Wf["sd"][top]).tolist()}
    th = pd.read_csv(f"{RES}/litbench_features/themes.csv").set_index("theme")
    info["themes"] = {t: {"features": [int(f) for f in str(th.members[t]).split()], "winner_has_more": float(th.winner_has_more[t])} for t in THEMES}

    # ---- reference stories and openings
    rng = np.random.default_rng(SEED)
    at = {k: i for i, k in enumerate(keys)}
    ok = lambda i: MIN_TOKENS <= n_tok[i] <= MAX_TOKENS
    good = te[[ok(c) and ok(r) for c, r in zip(te.c, te.r)]]
    good = good.groupby("group").sample(1, random_state=SEED)                # one pair per prompt
    pick = good.sample(N_PAIRS, random_state=SEED).sort_values("row")
    stories = []
    for _, p in pick.iterrows():
        for role, col, key, i in [("winner", "chosen_story", p.chosen_key, p.c), ("loser", "rejected_story", p.rejected_key, p.r)]:
            stories.append({"key": key, "role": role, "row": int(p.row), "column": col, "group": int(p.group), "tokens_in_first_run": int(n_tok[i]),
                            "probe_score": float(score[i]), "first_run_row": int(i)})
    info["openings"] = stories
    ref = rng.choice(len(stories), N_REFERENCE, replace=False)
    ref_rows = np.array([stories[j]["first_run_row"] for j in ref])
    info["reference"] = [dict(stories[j], review_score=float(sc["review cue's last token, later layer"][at[stories[j]["key"]]])) for j in ref]
    SL.say(f"{len(stories)} openings from {len(pick)} test pairs of different prompts; {len(ref)} reference stories")
    np.savez(f"{OUT}/inputs.npz", probe_w=w.astype(np.float32), probe_mu=mu.astype(np.float32), probe_sd=sd.astype(np.float32),
             dir_mean_difference=dirs["mean_difference"].astype(np.float32),
             cue_w=cue["w"].astype(np.float32), cue_mu=cue["mu"].astype(np.float32), cue_sd=cue["sd"].astype(np.float32),
             ref_story_mean=D[ref_rows], ref_cue_last=raw[[at[stories[j]["key"]] for j in ref]])
    json.dump(info, open(f"{OUT}/inputs.json", "w"), indent=1)
    SL.say(f"wrote {OUT}/inputs.npz ({os.path.getsize(f'{OUT}/inputs.npz') / 1e3:.0f} kB) and inputs.json")


if __name__ == "__main__":
    main()
