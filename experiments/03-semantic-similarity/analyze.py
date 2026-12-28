"""Do plateau widths track human similarity ratings? analyze.py RUN.npz --out results/NAME   (comparisons: PLAN.md)"""
import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
quantile_width = runpy.run_path(str(HERE.parent / "02-depth-scaling/analyze.py"))["quantile_width"]


def ranks(x):
    """Average ranks along the last axis, ties shared, centered."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return r - r.mean()


def spearman(x, y, given=()):
    """Spearman correlation, or partial Spearman after regressing the ranks of `given` out of both ranks."""
    rx, ry = ranks(x), ranks(y)
    if len(given):
        Z = np.stack([ranks(z) for z in given], 1)
        rx, ry = (r - Z @ np.linalg.lstsq(Z, r, rcond=None)[0] for r in (rx, ry))
    return rx @ ry / np.sqrt((rx @ rx) * (ry @ ry))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = np.load(args.run)
    rows = [list(csv.DictReader(open(HERE / "pairs.csv")))[i] for i in run["index"]]
    rating = np.array([float(r["simlex"]) for r in rows])
    width = quantile_width(run["D"].astype(np.float64))  # [pair, depth]
    x = dict(width=width[:, -1], word2vec=np.array([float(r["word2vec"]) for r in rows]), token_embedding=run["wte"],
             stream_at_patch=run["cosine"][:, 0], stream_at_last_block=run["cosine"][:, -1], next_token=-run["js"])
    log_id = np.log([[int(r["token_a"]) + 1, int(r["token_b"]) + 1] for r in rows])
    commonness, gap = -log_id.mean(1), np.abs(log_id[:, 0] - log_id[:, 1])
    stream = ("stream_at_patch", "stream_at_last_block")

    statistics = {f"{name} ~ rating": lambda s, name=name: spearman(x[name][s], rating[s]) for name in x}
    statistics |= {
        "width ~ rating | word2vec": lambda s: spearman(x["width"][s], rating[s], [x["word2vec"][s]]),
        "width ~ rating | stream": lambda s: spearman(x["width"][s], rating[s], [x[k][s] for k in stream]),
        "width ~ rating | word2vec, stream":
            lambda s: spearman(x["width"][s], rating[s], [x[k][s] for k in ("word2vec", *stream)]),
        "word2vec ~ rating | width": lambda s: spearman(x["word2vec"][s], rating[s], [x["width"][s]]),
        "(width ~ rating) - (word2vec ~ rating)":
            lambda s: spearman(x["width"][s], rating[s]) - spearman(x["word2vec"][s], rating[s]),
        "width ~ next_token": lambda s: spearman(x["width"][s], x["next_token"][s]),
    }
    # Exploratory, added after the pilot showed that static token embeddings beat both width and word2vec.
    everything_else = [k for k in x if k != "width"]
    statistics |= {
        "exploratory: width ~ rating | token_embedding":
            lambda s: spearman(x["width"][s], rating[s], [x["token_embedding"][s]]),
        "exploratory: token_embedding ~ rating | width":
            lambda s: spearman(x["token_embedding"][s], rating[s], [x["width"][s]]),
        "exploratory: width ~ rating | all others":
            lambda s: spearman(x["width"][s], rating[s], [x[k][s] for k in everything_else]),
        "exploratory: (width ~ rating) - (token_embedding ~ rating)":
            lambda s: spearman(x["width"][s], rating[s]) - spearman(x["token_embedding"][s], rating[s]),
        "exploratory: width ~ token_embedding": lambda s: spearman(x["width"][s], x["token_embedding"][s]),
        # Common words get low token ids (early BPE merges), so ids stand in for word frequency.
        "exploratory: width ~ frequency": lambda s: spearman(x["width"][s], commonness[s]),
        "exploratory: width ~ rating | frequency":
            lambda s: spearman(x["width"][s], rating[s], [commonness[s], gap[s]]),
        "exploratory: width ~ rating | token_embedding, frequency":
            lambda s: spearman(x["width"][s], rating[s], [x["token_embedding"][s], commonness[s], gap[s]]),
    }
    n = len(rating)
    resamples = np.random.default_rng(1907).integers(0, n, size=(3000, n))
    table = {}
    for name, statistic in statistics.items():
        table[name] = dict(value=float(statistic(np.arange(n))),
                           ci=np.percentile([statistic(s) for s in resamples], [2.5, 97.5]).tolist())
        print(f"{name:60s} {table[name]['value']:+.3f}  [{table[name]['ci'][0]:+.3f}, {table[name]['ci'][1]:+.3f}]")

    summary = dict(run=json.loads(str(run["record"])), n_pairs=n, statistics=table,
                   width_quantiles_5_25_50_75_95=np.percentile(width[:, -1], [5, 25, 50, 75, 95]).tolist(),
                   width_vs_rating_by_depth=[float(spearman(width[:, d], rating)) for d in range(width.shape[1])])
    print("width quantiles", np.round(summary["width_quantiles_5_25_50_75_95"], 3))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(summary, indent=1) + "\n")
    with open(f"{args.out}.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["word_a", "word_b", "simlex", *x])
        out.writerows([r["word_a"], r["word_b"], r["simlex"], *(f"{v[i]:.5f}" for v in x.values())]
                      for i, r in enumerate(rows))


if __name__ == "__main__":
    main()
