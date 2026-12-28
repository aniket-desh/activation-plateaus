"""Matched comparisons from results/matched-*.npz; writes results/summary.json.

Width is the 10-90% width of D_L(alpha) after the last block. For numbers and capitals the truth effect is the coefficient on
"one word is the true answer" in width ~ word pair + context + truth, so the same pairs are compared across contexts.
The permutation test reassigns which word plays the answer in each context.
"""
import itertools
import json
import runpy
from pathlib import Path

import numpy as np
from transformers import GPT2TokenizerFast

HERE = Path(__file__).parent
REVISION = "32b71b12589c2f8d625668d2335a01cac3249519"
quantile_width = runpy.run_path(str(HERE.parent / "02-depth-scaling/analyze.py"))["quantile_width"]


def load(name):
    run = np.load(HERE / f"results/matched-{name}.npz")
    return run["rows"], quantile_width(run["D"].astype(np.float64))[:, -1], run["angle"], run["log_p"]


def table(rows, width):
    """Width as [word pair, context], since every context has the same pairs in the same order."""
    contexts = list(dict.fromkeys(rows[:, 0]))
    pairs = rows[rows[:, 0] == contexts[0], 1:3]
    return contexts, pairs, width.reshape(len(contexts), len(pairs)).T


def truth_effect(W, flips):
    """Coefficient on flips [pair, context] after removing pair and context means from both (balanced two-way design)."""
    center = lambda x: x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()
    return (center(W) * center(flips)).sum() / (center(flips) ** 2).sum()


def nouns():
    """Both noun sets joined: contexts, pairs, then [pair, context] width, patch angle, last-block angle, and the kind."""
    parts = [(rows, table(rows, width), *(table(rows, angle[:, depth])[2] for depth in (0, -1)))
             for rows, width, angle, _ in map(load, ("nouns", "rare-nouns"))]
    joined = [np.concatenate(x) for x in zip(*((t[1], t[2], a0, a1, rows[: len(t[1]), 3]) for rows, t, a0, a1 in parts))]
    return parts[0][1][0], *joined


def main():
    summary = {}
    for name in ("numbers", "capitals"):
        rows, width, angle, log_p = load(name)
        contexts, pairs, W = table(rows, width)
        flips = table(rows, (rows[:, 3] == "true").astype(float))[2]
        words = list(dict.fromkeys(pairs.ravel()))
        answers = [next(w for w in words if all(w in p for p in pairs[flips[:, c] == 1])) for c in range(len(contexts))]
        effect = truth_effect(W, flips)
        # Null: some other word plays the answer in each context. Distinct answers stay distinct, shared ones stay shared.
        unique = list(dict.fromkeys(answers))
        has = {w: (pairs == w).any(1).astype(float) for w in words}
        choices = list(itertools.permutations(words, len(unique)))
        if len(choices) > 5000:
            rng = np.random.default_rng(1907)
            choices = [choices[i] for i in rng.choice(len(choices), 5000, replace=False)]
        null = np.array([truth_effect(W, np.stack([has[c[unique.index(a)]] for a in answers], 1)) for c in choices])
        summary[name] = dict(
            n_pairs=len(pairs), n_contexts=len(contexts), answers=dict(zip(contexts, answers)),
            mean_width_with_true=W[flips == 1].mean(), mean_width_without=W[flips == 0].mean(),
            truth_effect=effect, truth_effect_on_angle_deg=truth_effect(table(rows, angle[:, 0])[2], flips),
            permutation_p=(1 + (np.abs(null) >= abs(effect) - 1e-12).sum()) / (1 + len(null)),
            permutation_95=np.quantile(null, [0.025, 0.975]).tolist(),
            effect_per_context={c: float(np.mean((W - W.mean(1, keepdims=True))[flips[:, i] == 1, i])
                                         - np.mean((W - W.mean(1, keepdims=True))[flips[:, i] == 0, i]))
                                for i, c in enumerate(contexts)},
            answer_ranked_first=[words[int(np.argmax(row))] == a for row, a in zip(log_p, answers)],
            answer_probability=[float(np.exp(row[words.index(a)])) for row, a in zip(log_p, answers)])

    contexts, pairs, W, theta, last, kind = nouns()
    summary["nouns"] = {k: dict(n=int((kind == k).sum()), width=dict(zip(contexts, W[kind == k].mean(0))),
                                angle_deg=dict(zip(contexts, theta[kind == k].mean(0)))) for k in dict.fromkeys(kind)}
    # Common words get low token ids (early BPE merges), so ids stand in for word frequency, as in experiment 03.
    tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2-large", revision=REVISION)
    log_id = np.log([[tokenizer(" " + word).input_ids[0] + 1 for word in pair] for pair in pairs])
    dummies = [np.isin(kind, ["animal"]), np.isin(kind, ["object", "rare object"]), np.isin(kind, ["abstract", "rare abstract"])]
    once = ~((kind == "rare object") & (pairs[:, 1] == "lamp"))  # lamp is in both object lists; count it once in the fits
    for c, context in enumerate(contexts):
        y, fits = W[:, c], {}
        # How much of the width do the angles and word frequency explain, and does the noun kind add anything?
        angles = [theta[:, c], last[:, c]]
        for label, columns in {"patch angle": angles[:1], "patch angle + frequency": [angles[0], *log_id.T],
                               "patch angle + frequency + kind": [angles[0], *log_id.T, *dummies],
                               "both angles + frequency": [*angles, *log_id.T],
                               "both angles + frequency + kind": [*angles, *log_id.T, *dummies]}.items():
            X, z = np.stack([np.ones(len(y)), *columns], 1).astype(float)[once], y[once]
            beta, *_ = np.linalg.lstsq(X, z, rcond=None)
            fits[label] = dict(r2=1 - ((z - X @ beta) ** 2).sum() / ((z - z.mean()) ** 2).sum(), coefficients=beta[1:].tolist())
        # Pairs share words, so compare second words: exact test over all relabelings of the 6 + 6 words of two kinds.
        by_word = {k: {w: y[(kind == k) & (pairs[:, 1] == w)].mean() for w in dict.fromkeys(pairs[kind == k, 1])}
                   for k in dict.fromkeys(kind) if k != "mammal"}
        fits["mean width by second word"] = by_word
        for k in by_word:
            if k != "animal":
                pool = np.array([*by_word["animal"].values(), *by_word[k].values()])
                gaps = [pool[list(s)].mean() - np.delete(pool, s).mean() for s in itertools.combinations(range(12), 6)]
                fits[f"animal - {k}"] = dict(gap=gaps[0], exact_p=float(np.mean(np.abs(gaps) >= abs(gaps[0]) - 1e-12)))
        summary["nouns"][f"width in '{context}'"] = fits
    (HERE / "results/summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
