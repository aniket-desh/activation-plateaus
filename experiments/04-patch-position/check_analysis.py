"""Run the verdicts of analyze.py on made-up widths whose cause is known. No model output is used."""
import numpy as np

from analyze import compare, predictions, slowing

rng = np.random.default_rng(0)
PATCHES = [2, 5, 11, 17, 23, 29]
falling, rising = 0.12 * np.exp(-np.arange(36) / 15), 0.02 + 0.002 * np.arange(36)  # rate of block or distance j
ids = np.concatenate([np.arange(128)[None], rng.integers(0, 128, (1000, 128))])
amplitude = np.exp(0.2 * rng.normal(size=(128, 1)))  # pairs sharpen at different speeds


def widths(rate, w):
    """log W when a block's rate is rate(distance)^(1 - w) * rate(position)^w."""
    Y = {}
    for p in PATCHES:
        L = np.arange(1, 36 - p)
        drop = np.cumsum(rate[L] ** (1 - w) * rate[p + L] ** w)
        Y[p] = np.log(0.8) - amplitude * np.concatenate([[0], drop]) + 0.01 * rng.normal(size=(128, 36 - p))
    return Y


for label, rate, w in [("distance only, slowing", falling, 0), ("distance only, speeding up", rising, 0),
                       ("position only", falling, 1), ("20% position", falling, 0.2), ("50% position", falling, 0.5)]:
    Y = widths(rate, w)
    pairs = [(p, q) for p in PATCHES for q in PATCHES if p < q]
    c = compare({m: [Y[q][:, 1:] - predictions(Y, p, q)[m] for p, q in pairs]
                 for m in ("distance", "position", "unchanged")}, ids)
    d = slowing(Y[2], ids, (5, 12), (17, 24))
    print(f"{label:27s} -> {c['verdict']:30s} distance {c['distance']['value']:.3f} (worst {c['distance']['worst_pair']:.3f}), "
          f"position {c['position']['value']:.3f}, unchanged {c['unchanged']['value']:.3f}; rate change {d['change']:+.4f} {np.round(d['ci'], 4)}")
