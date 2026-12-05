"""Word-by-word scores for the LitBench test stories: where in a story the probe's score comes from, and why.

    PYTHONPATH=src .venv/bin/python src/litbench_tokens.py

The Colab notebook (notebooks/litbench_tokens_novels_colab.ipynb, Part A) read the 5,248 test stories again and
saved, for every token (a word or word piece):

  sae      the token's push on the SAE probe's score. A feature's push at a token is its activation there, times
           the probe's weight for the feature, times how much the score moves when the feature's story average
           moves. A token's push is the sum over features. The mean push over a story's tokens follows the
           probe's score closely, but is not identical to it (the probe takes a logarithm of each story average).
  dense    the token's score under the dense probe. The mean over a story's tokens is exactly the story's score,
           and the mean over the first N tokens is exactly the score of a reader who stops after N tokens.
  themes   the push from each of the ten themes of litbench_themes.py.
  top_idx, top_val   the 8 features that push most at the token, and their pushes.

Here a token's push is always measured against the average token: the mean push over all tokens of all test
stories is subtracted, so a positive value means "better than an average token".

Sections, each printed and saved under results/litbench_tokens/:
  1 checks      the token files against the stored story scores
  2 position    how well the winner is picked from the first N tokens, the last N tokens, or one tenth alone
  3 spread      is the score a property of the whole text, or of a few places in it?
  4 tokens      which kinds of token, and which single tokens, carry the gap between winner and loser
  5 themes      the gap by theme and by tenth of the story
  6 features    the features behind the highest and lowest tokens
  7 passages    the highest- and lowest-scoring passages of 40 tokens, with their themes and features
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from litbench_families import boot_means
from litbench_themes import THEMES

DATA, RES = os.environ.get("CS230_DATA", "data"), os.environ.get("CS230_RESULTS", "results")
TOK, OUT = f"{DATA}/features/litbench_L12_tokens", f"{RES}/litbench_tokens"
PROBE = f"{RES}/litbench_probe"
THEME_NAMES = list(THEMES)             # the order the notebook saved the theme columns in
FIRST = [8, 16, 32, 64, 128, 256, 512]   # tokens read from the start, or from the end
N_TENTHS, SEG = 10, 20                 # tenths for position; twentieths for the spread test
PASSAGE = 40                           # tokens in a passage
MIN_COUNT, MIN_STORIES = 300, 150      # a single token is listed only if it is this common
NOTE = re.compile(      # a note to readers: an "Edit:" line, thanks for reading, links, requests for feedback
    r"(?im)^[\s\(\[\*_#>~-]*(edit|edits|edited|eta|update|updated|p\.?s\.?|note|notes|a/n|author'?s? note|tl;?dr)\b[\s\d\*_]*[:\-\)\]]"
    r"|thanks?( you)?( so much| all)? for (reading|the (gold|silver|platinum|awards?|upvotes?|feedback|read|support|kind)|all the|your (feedback|support|kind))"
    r"|kind stranger|(any|all|constructive|welcome|appreciate\w*)\W+(\w+\W+){0,3}(feedback|critici[sz]m|critique)|(feedback|critici[sz]m|critique)\W+(\w+\W+){0,3}(welcome|appreciated)"
    r"|\bcc (is )?(welcome|appreciated)|upvote|\br/\w+|/r/\w+|subreddit|https?://|\bmy sub\b"
    r"|first (post|story|wp|prompt|attempt|response|submission)|first time (writing|posting|here|doing|responding)|hope you (all )?(enjoy|like)"
    r"|part (2|two|ii|3)\b.{0,40}(below|comment|reply)|continued (below|in the comments)|more (stories|of my)|\b(word|character) (count|limit)")
FUNCTION_WORDS = set("""a an the and or but nor so yet for of to in on at by with from into onto over under up down out
off about as than then that this these those there here it its is am are was were be been being have has had having do
does did will would shall should can could may might must not no if when while because though although since until
unless i me my mine myself we us our ours you your yours he him his she her hers they them their theirs who whom whose
which what where why how all any both each few more most other some such only own same too very just also""".split())


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")


def read_tokens(with_words=True):
    """Every saved token of every test story, as long arrays. Story i owns tokens ptr[i]:ptr[i + 1]."""
    keys, n, push, parts, words = [], [], [], {k: [] for k in ["sae", "dense", "themes", "top_idx", "top_val"]}, []
    for path in sorted(glob.glob(f"{TOK}/chunk_*.npz")):
        with np.load(path) as z:
            keys += z["keys"].tolist(); n += z["n_tokens"].tolist(); push += z["story_push"].tolist()
            for k in parts:
                parts[k].append(z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k])
            if with_words:
                for story in z["tokens_utf8"].tobytes().decode("utf-8").split("\x1e"):
                    words += story.split("\x1f")
    T = {k: np.concatenate(v) for k, v in parts.items()}
    T.update(keys=np.array(keys), n=np.array(n, np.int64), story_push=np.array(push, np.float64))
    T["ptr"] = np.concatenate([[0], np.cumsum(T["n"])])
    T["story"] = np.repeat(np.arange(len(keys)), T["n"])           # which story each token belongs to
    T["pos"] = np.arange(T["ptr"][-1]) - T["ptr"][T["story"]]      # the token's place in its story, from 0
    if with_words:
        assert len(words) == T["ptr"][-1], "token texts and token scores have different lengths"
        T["words"] = np.array(words, dtype=object)
    return T


def test_pairs(keys):
    """The test pairs as row numbers into the token stories: winner (c), loser (r), and the prompt group."""
    P = pd.read_csv(f"{DATA}/features/litbench_L12_16k_slices/pairs_keys.csv")
    at = {k: i for i, k in enumerate(keys)}
    te = P[(P.split == "test") & P.chosen_key.isin(at) & P.rejected_key.isin(at)]
    return te.chosen_key.map(at).to_numpy(), te.rejected_key.map(at).to_numpy(), te.group.to_numpy()


def seg_sum(v, ptr):
    """Sum of v over each story's tokens."""
    return np.add.reduceat(v, ptr[:-1], axis=0)


def acc_ci(margin, grp):
    """Share of pairs with the winner ahead (a tie counts as half), in percent, with a 95% interval over prompts."""
    if margin.ndim == 1:
        margin = margin[:, None]
    win = (margin > 0) + 0.5 * (margin == 0)
    lo, hi = boot_means(win, grp)
    return 100 * win.mean(0), 100 * lo, 100 * hi


def mean_ci(V, grp):
    if V.ndim == 1:
        V = V[:, None]
    lo, hi = boot_means(V, grp)
    return V.mean(0), lo, hi


def note_starts(T):
    """For every story, the token where a note to readers starts in its last 30%, or the story's length if none.

    The cut is made at the start of the line holding the note, or at the note itself if that line is long."""
    W, ptr, n = T["words"], T["ptr"], T["n"]
    cut = n.copy()
    for s in range(len(n)):
        toks = [w.replace("\u2581", " ") for w in W[ptr[s]:ptr[s + 1]]]
        text, ends = "".join(toks), np.cumsum([len(t) for t in toks])
        lo = int(0.7 * n[s])
        lo_char = int(ends[lo - 1]) if lo > 0 else 0
        m = NOTE.search(text, lo_char)
        if m:
            line = max(text.rfind("\n", 0, m.start()) + 1, lo_char)
            cut[s] = np.searchsorted(ends, line if m.start() - line <= 300 else m.start(), side="right")
    return cut


def kind_of(w):
    """A coarse class for a token, from its text alone."""
    if "\n" in w:
        return "paragraph break" if w.count("\n") >= 2 else "single line break"
    s = w.replace("▁", "").strip()
    if s == "":
        return "other"
    if any(ch in s for ch in "\"“”"):
        return "quotation mark"
    if s[-1] in ".!?" and not any(ch.isalnum() for ch in s):
        return "sentence end (. ! ?)"
    if not any(ch.isalnum() for ch in s):
        return "comma" if s == "," else "other punctuation"
    if any(ch.isdigit() for ch in s):
        return "other"
    if not w.startswith("▁"):
        return "word piece (rest of a word)"
    if s.lower() in FUNCTION_WORDS:
        return "function word"
    return "name or capitalised word" if s[0].isupper() else "content word"


def load_labels():
    """Which theme each theme feature belongs to."""
    return None, {f: name for name, (_, fs) in THEMES.items() for f in fs}


def main():
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/log.txt", "w").close()
    res = {}
    T = read_tokens()
    ptr, n, story, pos = T["ptr"], T["n"], T["story"], T["pos"]
    c, r, grp = test_pairs(T["keys"])
    N = len(n)
    say(f"{N} stories, {ptr[-1]:,} tokens, {len(c)} test pairs from {len(np.unique(grp))} prompts")

    # ---- 1. checks ---------------------------------------------------------------------------------------------
    sc = pd.read_csv(f"{PROBE}/scores.csv").set_index("key").loc[T["keys"]]
    cache_keys = open(f"{DATA}/cache/litbench/keys.txt").read().split()
    at = {k: i for i, k in enumerate(cache_keys)}
    n_cache = np.load(f"{DATA}/cache/litbench/n_tokens.npy")[[at[k] for k in T["keys"]]]
    sae_mean, dense_mean = seg_sum(T["sae"].astype(np.float64), ptr) / n, seg_sum(T["dense"].astype(np.float64), ptr) / n
    res["checks"] = {
        "stories": int(N), "tokens": int(ptr[-1]), "test_pairs": int(len(c)),
        "token_counts_equal_to_first_run": float((n_cache == n).mean()),
        "dense_max_abs_diff_token_mean_vs_story_score": float(np.abs(dense_mean - sc.dense.to_numpy()).max()),
        "sae_corr_token_mean_vs_probe_score": float(np.corrcoef(sae_mean, sc.sae_mean)[0, 1]),
        "accuracy_probe_score": float(acc_ci(sc.sae_mean.to_numpy()[c] - sc.sae_mean.to_numpy()[r], grp)[0][0]),
        "accuracy_sum_of_token_pushes": float(acc_ci(sae_mean[c] - sae_mean[r], grp)[0][0]),
        "accuracy_dense_score": float(acc_ci(sc.dense.to_numpy()[c] - sc.dense.to_numpy()[r], grp)[0][0]),
    }
    assert res["checks"]["token_counts_equal_to_first_run"] == 1 and res["checks"]["dense_max_abs_diff_token_mean_vs_story_score"] < 0.01
    mu = {"sae": float(T["sae"].mean(dtype=np.float64)), "dense": float(T["dense"].mean(dtype=np.float64))}
    sd_tok = {k: float(T[k].std(dtype=np.float64)) for k in mu}
    sd_story = {"sae": float(sae_mean.std()), "dense": float(dense_mean.std())}
    res["scale"] = {"mean_token": mu, "sd_over_tokens": sd_tok, "sd_over_stories": sd_story,
                    "mean_gap_winner_minus_loser": {"sae": float((sae_mean[c] - sae_mean[r]).mean()),
                                                    "dense": float((dense_mean[c] - dense_mean[r]).mean())}}
    say("\n1. CHECKS\n" + json.dumps(res["checks"], indent=1) + "\n" + json.dumps(res["scale"], indent=1))
    E = {k: T[k].astype(np.float64) - mu[k] for k in mu}        # each token against the average token

    # Is the probe worse on long stories? Accuracy of the stored probe scores by the length of the pair's longer story.
    longer = np.maximum(n[c], n[r])
    res["accuracy_by_length"] = {}
    for lo_n, hi_n in [(0, 500), (500, 800), (800, 1200), (1200, 1600), (1600, 10 ** 6)]:
        m = (longer >= lo_n) & (longer < hi_n)
        row = {"pairs": int(m.sum())}
        for k in ["sae_mean", "dense"]:
            v = sc[k].to_numpy()
            a_, lo_, hi_ = acc_ci((v[c] - v[r])[m], grp[m])
            row[k] = [round(float(a_[0]), 1), round(float(lo_[0]), 1), round(float(hi_[0]), 1)]
        res["accuracy_by_length"][f"longer story has {lo_n} to {hi_n} tokens" if hi_n < 10 ** 6 else f"longer story has {lo_n} tokens or more"] = row
    res["accuracy_by_length"]["median_tokens_per_story"] = float(np.median(n))
    res["accuracy_by_length"]["longest_story_tokens"] = int(n.max())
    say("\nAccuracy by story length:\n" + json.dumps(res["accuracy_by_length"], indent=1))

    # ---- 2. position -------------------------------------------------------------------------------------------
    say("\n2. POSITION: share of test pairs where the winner is ahead, reading only part of each story")
    cut = note_starts(T)                    # where a note to readers starts; the story's length if it has none
    noted = cut < n
    clean = ~noted[c] & ~noted[r]           # pairs where neither story ends with a note
    res["notes"] = {"stories_with_a_note_at_the_end": float(noted.mean()), "winners": float(noted[c].mean()), "losers": float(noted[r].mean()),
                    "median_note_tokens": float(np.median((n - cut)[noted])), "pairs_with_no_note_in_either_story": int(clean.sum())}
    say(json.dumps(res["notes"], indent=1))
    rows = []
    cum = {k: np.concatenate([[0], np.cumsum(E[k])]) for k in E}

    def span_mean(k, a, b, end=None):
        """Mean of E[k] over tokens a:b of each story (per-story offsets, clipped to 0..end; end = story length)."""
        end = n if end is None else end
        a, b = np.clip(a, 0, end), np.clip(b, 0, end)
        return (cum[k][ptr[:-1] + b] - cum[k][ptr[:-1] + a]) / np.maximum(b - a, 1)

    zero = np.zeros(N, np.int64)
    spans = ([("first N tokens", f"{m}", lambda e, m=m: (zero, zero + m)) for m in FIRST]
             + [("middle N tokens", f"{m}", lambda e, m=m: (e // 2 - m // 2, e // 2 + m // 2)) for m in FIRST]
             + [("last N tokens", f"{m}", lambda e, m=m: (e - m, e)) for m in FIRST]
             + [("first share", f"{10 * q}%", lambda e, q=q: (zero, (e * q) // 10)) for q in range(1, 11)]
             + [("one tenth alone", f"{q + 1}", lambda e, q=q: ((e * q) // 10, (e * (q + 1)) // 10)) for q in range(10)])
    part_scores = {}
    for name, label, f in spans:
        row = {"reading": name, "part": label}
        for k in E:
            v = span_mean(k, *f(n))
            part_scores[(name, label, k)] = v
            m, lo, hi = acc_ci(v[c] - v[r], grp)
            row.update({f"{k}_acc": m[0], f"{k}_lo": lo[0], f"{k}_hi": hi[0]})
            vc = span_mean(k, *f(cut), end=cut)                 # the same part, counted after cutting notes off
            row[f"{k}_acc_notes_cut"] = acc_ci(vc[c] - vc[r], grp)[0][0]
            row[f"{k}_acc_pairs_without_notes"] = acc_ci((v[c] - v[r])[clean], grp[clean])[0][0]
        rows.append(row)
    pos_tab = pd.DataFrame(rows)
    pos_tab.to_csv(f"{OUT}/position.csv", index=False)
    say(pos_tab.round(1).to_string(index=False))
    res["position_differences"] = {}
    for m in [64, 256]:                      # is the end better than the middle, and the middle better than the start?
        for k in E:
            win = {w: ((part_scores[(f"{w} N tokens", f"{m}", k)][c] - part_scores[(f"{w} N tokens", f"{m}", k)][r]) > 0).astype(float) for w in ["first", "middle", "last"]}
            for x, y in [("last", "middle"), ("middle", "first"), ("last", "first")]:
                d, lo, hi = mean_ci(win[x] - win[y], grp)
                res["position_differences"][f"{k}: {x} {m} minus {y} {m} tokens, points"] = [round(100 * d[0], 2), round(100 * lo[0], 2), round(100 * hi[0], 2)]
    say(json.dumps(res["position_differences"], indent=1))
    # the gap itself by tenth, in units of the whole-story gap
    tenth = np.minimum((pos * N_TENTHS) // n[story], N_TENTHS - 1)
    cell = story * N_TENTHS + tenth
    cnt = np.bincount(cell, minlength=N * N_TENTHS).reshape(N, N_TENTHS)
    gap_rows = []
    for k in E:
        m10 = np.bincount(cell, E[k], minlength=N * N_TENTHS).reshape(N, N_TENTHS) / np.maximum(cnt, 1)
        g, lo, hi = mean_ci(m10[c] - m10[r], grp)
        whole = float((span_mean(k, zero, n)[c] - span_mean(k, zero, n)[r]).mean())
        for q in range(N_TENTHS):
            gap_rows.append({"score": k, "tenth": q + 1, "gap": g[q], "lo": lo[q], "hi": hi[q], "gap_over_whole_story_gap": g[q] / whole})
    gap_tab = pd.DataFrame(gap_rows)
    gap_tab.to_csv(f"{OUT}/gap_by_tenth.csv", index=False)
    say("\nGap (winner minus loser) in each tenth, as a multiple of the whole-story gap:")
    say(gap_tab.pivot(index="score", columns="tenth", values="gap_over_whole_story_gap").round(2).to_string())

    # ---- 3. spread ---------------------------------------------------------------------------------------------
    say("\n3. SPREAD: is the score a property of the whole text?")
    long = n >= 200
    segi = np.minimum((pos * SEG) // n[story], SEG - 1)
    cell = story * SEG + segi
    cnt = np.bincount(cell, minlength=N * SEG).reshape(N, SEG)
    res["spread"] = {}
    for k in E:
        M = np.bincount(cell, E[k], minlength=N * SEG).reshape(N, SEG) / np.maximum(cnt, 1)
        Ml = M[long]
        between, total = Ml.mean(1).var(), Ml.var()
        within = ((Ml - Ml.mean(1, keepdims=True)) ** 2).mean()
        odd, even = Ml[:, 1::2].mean(1), Ml[:, 0::2].mean(1)
        first, second = Ml[:, :SEG // 2].mean(1), Ml[:, SEG // 2:].mean(1)
        ahead = (M[c] > M[r]).mean(1)                      # share of twentieths where the winner is ahead, per pair
        both = long[c] & long[r]
        correct = (M[c].mean(1) > M[r].mean(1))
        # how many of the 20 twentieths must be removed (those most in the winner's favour) before the pick flips
        d = np.sort((M[c] - M[r])[both & correct], axis=1)[:, ::-1]
        rest = d.sum(1, keepdims=True) - np.cumsum(d, axis=1)
        flips = (rest <= 0).argmax(1) + 1
        res["spread"][k] = {
            "stories_with_200_tokens_or_more": int(long.sum()),
            "share_of_a_twentieths_variance_shared_by_its_story": float((total - within) / total),
            "sd_of_twentieth_within_story": float(np.sqrt(within)), "sd_of_story_mean": float(np.sqrt(between)),
            "corr_odd_vs_even_twentieths": float(np.corrcoef(odd, even)[0, 1]),
            "corr_first_half_vs_second_half": float(np.corrcoef(first, second)[0, 1]),
            "mean_share_of_twentieths_with_winner_ahead": float(ahead[both].mean()),
            "same_when_probe_is_right": float(ahead[both & correct].mean()),
            "same_when_probe_is_wrong": float(ahead[both & ~correct].mean()),
            "median_twentieths_removed_to_flip_a_right_pick": float(np.median(flips)),
            "share_of_right_picks_flipped_by_removing_one_twentieth": float((flips == 1).mean()),
            "share_flipped_by_removing_two_or_fewer": float((flips <= 2).mean()),
        }
    say(json.dumps(res["spread"], indent=1))

    # ---- 4. kinds of token and single tokens -------------------------------------------------------------------
    say("\n4. TOKENS: which kinds of token carry the gap between winner and loser (SAE push)")
    vocab, tid = np.unique(T["words"].astype(str), return_inverse=True)
    kinds = sorted({kind_of(w) for w in vocab})
    kid = np.array([kinds.index(kind_of(w)) for w in vocab])[tid]
    K = len(kinds)
    cell = story * K + kid
    cnt = np.bincount(cell, minlength=N * K).reshape(N, K).astype(float)
    share = cnt / n[:, None]
    krows = {}
    for k in E:
        tot = np.bincount(cell, E[k], minlength=N * K).reshape(N, K)
        contrib = tot / n[:, None]                               # each kind's part of the story's mean push
        per = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        pooled = np.bincount(kid, E[k], minlength=K) / np.bincount(kid, minlength=K)
        per_f = np.where(np.isnan(per), pooled, per)             # a story without the kind gets the pooled mean
        d_share, m_share = share[c] - share[r], (share[c] + share[r]) / 2
        d_per, m_per = per_f[c] - per_f[r], (per_f[c] + per_f[r]) / 2
        more, each = d_share * m_per, m_share * d_per            # "more of them" + "each one pushes more" = the gap
        g, glo, ghi = mean_ci(contrib[c] - contrib[r], grp)
        gm, ge = more.mean(0), each.mean(0)
        whole = (contrib[c] - contrib[r]).sum(1).mean()
        krows[k] = pd.DataFrame({"kind": kinds, "share_of_tokens_pct": 100 * share.mean(0), "mean_push": pooled,
                                 "share_winner_pct": 100 * share[c].mean(0), "share_loser_pct": 100 * share[r].mean(0),
                                 "gap": g, "gap_lo": glo, "gap_hi": ghi, "gap_pct_of_total": 100 * g / whole,
                                 "from_more_of_them_pct": 100 * gm / whole, "from_each_pushing_more_pct": 100 * ge / whole})
        krows[k].sort_values("gap", ascending=False).to_csv(f"{OUT}/kinds_{k}.csv", index=False)
    say(krows["sae"].sort_values("gap", ascending=False).round(3).to_string(index=False))
    say("\nThe same with the dense probe's token scores:")
    say(krows["dense"].sort_values("gap", ascending=False)[["kind", "mean_push", "gap_pct_of_total", "from_more_of_them_pct", "from_each_pushing_more_pct"]].round(3).to_string(index=False))

    V = len(vocab)
    count = np.bincount(tid, minlength=V)
    n_stories = np.bincount(np.unique(tid.astype(np.int64) * N + story) // N, minlength=V)
    mean_e = np.bincount(tid, E["sae"], minlength=V) / np.maximum(count, 1)
    mean_d = np.bincount(tid, E["dense"], minlength=V) / np.maximum(count, 1)
    # per-pair difference in how often the token occurs, per 1,000 tokens
    common = np.flatnonzero((count >= MIN_COUNT) & (n_stories >= MIN_STORIES))
    col = np.full(V, -1); col[common] = np.arange(len(common))
    keep = col[tid] >= 0
    per_story = np.bincount(story[keep] * len(common) + col[tid[keep]], minlength=N * len(common)).reshape(N, len(common)) / n[:, None] * 1000
    tok_tab = pd.DataFrame({"token": [json.dumps(str(vocab[i]).replace("\u2581", " "), ensure_ascii=False)[1:-1] for i in common], "kind": [kind_of(vocab[i]) for i in common],
                            "count": count[common], "stories": n_stories[common], "mean_push": mean_e[common],
                            "mean_dense": mean_d[common], "total_push_per_story": mean_e[common] * count[common] / N,
                            "per_1000_winner": per_story[c].mean(0), "per_1000_loser": per_story[r].mean(0),
                            "winner_has_more_pct": 100 * ((per_story[c] > per_story[r]) + 0.5 * (per_story[c] == per_story[r])).mean(0)})
    tok_tab["log_ratio_winner_loser"] = np.log(tok_tab.per_1000_winner / tok_tab.per_1000_loser)
    tok_tab.sort_values("mean_push", ascending=False).to_csv(f"{OUT}/single_tokens.csv", index=False)
    words_only = tok_tab[tok_tab.kind.isin(["content word", "function word", "name or capitalised word"])]
    res["single_tokens"] = {
        "tokens_listed": int(len(tok_tab)),
        "spearman_mean_push_vs_more_common_in_winners": float(tok_tab.mean_push.corr(tok_tab.log_ratio_winner_loser, method="spearman")),
        "same_for_words_only": float(words_only.mean_push.corr(words_only.log_ratio_winner_loser, method="spearman")),
        "words_only": int(len(words_only)),
        "top_50_push_tokens_more_common_in_winners_pct": float(100 * (tok_tab.nlargest(50, "mean_push").log_ratio_winner_loser > 0).mean()),
        "bottom_50_push_tokens_more_common_in_winners_pct": float(100 * (tok_tab.nsmallest(50, "mean_push").log_ratio_winner_loser > 0).mean()),
    }
    say(json.dumps(res["single_tokens"], indent=1))
    show = ["token", "kind", "count", "mean_push", "per_1000_winner", "per_1000_loser"]
    say(f"\n{len(common)} tokens occur at least {MIN_COUNT} times in at least {MIN_STORIES} stories. Highest mean push:")
    say(tok_tab.nlargest(25, "mean_push")[show].round(2).to_string(index=False))
    say("Lowest mean push:")
    say(tok_tab.nsmallest(25, "mean_push")[show].round(2).to_string(index=False))

    # ---- 4b. two things that dominate the extreme tokens but hardly move a story's score -----------------------
    say("\n4b. EXTREMES: apostrophes late in long stories, and notes to readers")
    words = T["words"].astype(str)
    apo = (words == "'") | (words == "\u2019")
    late = pos >= 1536
    in_note = pos >= cut[story]
    part = lambda mask: seg_sum(np.where(mask, E["sae"], 0.0), ptr) / n
    acc1 = lambda v: float(acc_ci(v[c] - v[r], grp)[0][0])
    full_mean = seg_sum(E["sae"], ptr) / n
    res["extremes"] = {
        "apostrophes_share_of_tokens_pct": float(100 * apo.mean()),
        "mean_push_of_an_apostrophe_before_token_512": float(E["sae"][apo & (pos < 512)].mean()),
        "mean_push_of_an_apostrophe_from_token_1536": float(E["sae"][apo & late].mean()),
        "stories_longer_than_1536_tokens_pct": float(100 * (n > 1536).mean()),
        "tokens_with_abs_push_over_50": int((np.abs(E["sae"]) > 50).sum()),
        "of_these_apostrophes_pct": float(100 * apo[np.abs(E["sae"]) > 50].mean()),
        "accuracy_all_tokens": acc1(full_mean),
        "accuracy_without_apostrophe_tokens": acc1(full_mean - part(apo)),
        "apostrophes_share_of_gap_pct": float(100 * (part(apo)[c] - part(apo)[r]).mean() / (full_mean[c] - full_mean[r]).mean()),
        "note_tokens_share_of_tokens_pct": float(100 * in_note.mean()),
        "mean_push_of_a_note_token": float(E["sae"][in_note].mean()),
        "accuracy_without_note_tokens": acc1(span_mean("sae", zero, cut, end=cut)),
        "note_tokens_share_of_gap_pct": float(100 * (part(in_note)[c] - part(in_note)[r]).mean() / (full_mean[c] - full_mean[r]).mean()),
        "dense_accuracy_without_note_tokens": acc1(span_mean("dense", zero, cut, end=cut)),
    }
    say(json.dumps(res["extremes"], indent=1))

    # ---- 5. themes by tenth ------------------------------------------------------------------------------------
    say("\n5. THEMES: the gap between winner and loser by theme and by tenth of the story (SAE push)")
    th = T["themes"].astype(np.float64)
    other = T["sae"].astype(np.float64) - th.sum(1)
    cols = THEME_NAMES + ["All other features"]
    Vt = np.column_stack([th, other])
    cell = story * N_TENTHS + tenth
    cnt = np.bincount(cell, minlength=N * N_TENTHS).reshape(N, N_TENTHS)
    whole_gap = float((sae_mean[c] - sae_mean[r]).mean())
    trow, grid = [], np.zeros((len(cols), N_TENTHS))
    for j, name in enumerate(cols):
        tot = np.bincount(cell, Vt[:, j], minlength=N * N_TENTHS).reshape(N, N_TENTHS)
        part = tot / n[:, None]                                  # this theme's push in this tenth, as part of the story mean
        g, lo, hi = mean_ci((part[c] - part[r]).sum(1), grp)
        grid[j] = (part[c] - part[r]).mean(0) / whole_gap * 100
        level = tot.sum(1) / n
        trow.append({"theme": name, "mean_push_per_token": float(level.mean()), "gap": g[0], "gap_lo": lo[0], "gap_hi": hi[0],
                     "gap_pct_of_total": 100 * g[0] / whole_gap, "last_tenth_pct_of_theme_gap": 100 * grid[j, -1] / grid[j].sum(),
                     "winner_ahead_pct": 100 * float(((level[c] > level[r]) + 0.5 * (level[c] == level[r])).mean())})
    theme_tab = pd.DataFrame(trow)
    theme_tab.to_csv(f"{OUT}/themes.csv", index=False)
    pd.DataFrame(grid, index=cols, columns=[f"tenth_{q + 1}" for q in range(N_TENTHS)]).to_csv(f"{OUT}/themes_by_tenth.csv")
    say(theme_tab.round(3).to_string(index=False))
    say("\nPercent of the whole gap, by theme (rows) and tenth (columns):")
    say(pd.DataFrame(grid, index=cols, columns=range(1, N_TENTHS + 1)).round(1).to_string())

    # ---- 6. features behind the highest and lowest tokens -------------------------------------------------------
    say("\n6. FEATURES behind the highest and lowest tokens")
    _, theme_of = load_labels()
    top8 = np.abs(T["top_val"]).sum(dtype=np.float64)
    res["top8"] = {"mean_abs_push_of_top8_per_token": float(top8 / len(E["sae"])),
                   "corr_token_push_vs_sum_of_top8": float(np.corrcoef(T["sae"], T["top_val"].sum(1))[0, 1])}
    hi_cut, lo_cut = np.quantile(E["sae"], 0.99), np.quantile(E["sae"], 0.01)
    flat_idx, flat_tid = T["top_idx"].ravel(), np.repeat(tid, T["top_idx"].shape[1])

    def fires_on(f, k=6):
        """The tokens a feature most often sits on when it is among a token's 8 strongest pushes."""
        t = flat_tid[flat_idx == f]
        if len(t) == 0:
            return ""
        cnts = np.bincount(t, minlength=V)
        top = np.argsort(-cnts)[:k]
        return " ".join(json.dumps(str(vocab[i]).replace("\u2581", "_"), ensure_ascii=False)[1:-1] + f"({100 * cnts[i] / len(t):.0f}%)" for i in top if cnts[i] > 0)

    feat_tabs = {}
    for name, mask in [("highest 1% of tokens", E["sae"] >= hi_cut), ("lowest 1% of tokens", E["sae"] <= lo_cut), ("all tokens", np.ones(len(pos), bool))]:
        idx, val = T["top_idx"][mask].ravel().astype(np.int64), T["top_val"][mask].ravel().astype(np.float64)
        s, k = np.bincount(idx, val, minlength=16384), np.bincount(idx, minlength=16384)
        order = np.argsort(-np.abs(s))[:25]
        feat_tabs[name] = pd.DataFrame({"feature": order, "in_top8_pct_of_these_tokens": 100 * k[order] / mask.sum(), "push_per_token": s[order] / mask.sum(),
                                        "theme": [theme_of.get(int(f), "") for f in order], "most_common_tokens": [fires_on(f) for f in order]})
        feat_tabs[name].insert(0, "tokens", name)
        say(f"\n{name} ({mask.sum():,}); mean push {E['sae'][mask].mean():+.2f}; kinds: "
            + ", ".join(f"{kinds[i]} {100 * v:.0f}%" for i, v in sorted(enumerate(np.bincount(kid[mask], minlength=K) / mask.sum()), key=lambda t: -t[1])[:5]))
        say(feat_tabs[name].drop(columns="tokens").round(3).to_string(index=False))
    pd.concat(feat_tabs.values()).to_csv(f"{OUT}/features_at_extremes.csv", index=False)
    say(json.dumps(res["top8"], indent=1))

    # ---- 7. passages -------------------------------------------------------------------------------------------
    say(f"\n7. PASSAGES of {PASSAGE} tokens with the highest and lowest mean score")
    n_pass = n // PASSAGE
    first_pass = np.concatenate([[0], np.cumsum(n_pass)])
    pid = np.where(pos // PASSAGE < n_pass[story], first_pass[story] + pos // PASSAGE, -1)
    okp = pid >= 0
    P_n = int(n_pass.sum())
    p_story = np.repeat(np.arange(N), n_pass)
    p_start = np.concatenate([np.arange(k) for k in n_pass]) * PASSAGE
    story_part = lambda v: (np.bincount(p_story, v, minlength=N) / np.maximum(n_pass, 1))[p_story]
    usable = (p_start + PASSAGE <= cut[p_story]) & (p_start + PASSAGE <= 1536)        # no note, not in the late zone
    means = {"SAE push, every token": np.bincount(pid[okp], E["sae"][okp], minlength=P_n) / PASSAGE,
             "SAE push, apostrophes set aside": np.bincount(pid[okp], np.where(apo, 0.0, E["sae"])[okp], minlength=P_n) / PASSAGE,
             "dense score": np.bincount(pid[okp], E["dense"][okp], minlength=P_n) / PASSAGE}
    res["passages"] = {"passages": P_n, "usable_passages_no_note_and_before_token_1536": int(usable.sum())}
    for name, v in means.items():
        res["passages"][f"{name}: sd of a passage"] = float(v[usable].std())
        res["passages"][f"{name}: share of passage variance shared by its story"] = float(1 - np.mean((v - story_part(v))[usable] ** 2) / v[usable].var())
    won, lost = np.bincount(c, minlength=N), np.bincount(r, minlength=N)
    lines = []
    for name, restrict in [("SAE push, every token", False), ("SAE push, apostrophes set aside", True), ("dense score", True)]:
        v = np.where(usable, means[name], np.nan) if restrict else means[name]
        for title, order in [("HIGHEST", np.argsort(-np.nan_to_num(v, nan=-np.inf))), ("LOWEST", np.argsort(np.nan_to_num(v, nan=np.inf)))]:
            lines.append(f"\n===== {title} passages by {name}{' (notes cut, first 1,536 tokens)' if restrict else ''}; at most one per story =====")
            seen = set()
            for q in order:
                st = int(p_story[q])
                if st in seen:
                    continue
                seen.add(st)
                a0 = ptr[st] + p_start[q]
                text = "".join(T["words"][a0:a0 + PASSAGE]).replace("\u2581", " ")
                thp = th[a0:a0 + PASSAGE].mean(0)
                idx, val = T["top_idx"][a0:a0 + PASSAGE].ravel().astype(np.int64), T["top_val"][a0:a0 + PASSAGE].ravel().astype(np.float64)
                fs = np.bincount(idx, val, minlength=16384) / PASSAGE
                top = np.argsort(-np.abs(fs))[:5]
                lines.append(f"\n[{title} {len(seen)}] story {T['keys'][st][:8]} ({n[st]} tokens; won {won[st]}, lost {lost[st]} test pairs), tokens {p_start[q]}-{p_start[q] + PASSAGE}: "
                             f"SAE {means['SAE push, every token'][q]:+.2f}, dense {means['dense score'][q]:+.2f} (story means {sae_mean[st] - mu['sae']:+.2f}, {dense_mean[st] - mu['dense']:+.2f})")
                lines.append("  text: " + json.dumps(text, ensure_ascii=False))
                lines.append("  themes: " + ", ".join(f"{THEME_NAMES[j]} {thp[j]:+.2f}" for j in np.argsort(-np.abs(thp))[:3]))
                lines.append("  features: " + "; ".join(f"{f} {fs[f]:+.2f} [{theme_of.get(int(f), '') or fires_on(f, 4)}]" for f in top))
                if len(seen) == (8 if not restrict else 15):
                    break
    open(f"{OUT}/passages.txt", "w").write("\n".join(lines) + "\n")
    say(json.dumps(res["passages"], indent=1))
    say(f"passages written to {OUT}/passages.txt")

    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
