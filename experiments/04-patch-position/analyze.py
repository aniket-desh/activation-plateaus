"""Does sharpening depend on the distance from the patch or on the block's position in the model?

    analyze.py RUN.npz ... --out results/NAME [--metric path|endpoint] [--stride 2]

W[p][L] is the transition width L blocks after a patch made after block p. Each earlier patch p predicts each later
patch q without fitting anything:

    distance   log W[q][L] = log W[p][L]                                       (only the distance from the patch matters)
    position   log W[q][L] = log W[q][0] + log W[p][q - p + L] - log W[p][q - p]         (only the block's position does)

A third prediction, that the width doesn't change after the patch, is the baseline. Errors are pooled over the pairs of
patches without block 0 (the main test), over the predictions from block 0, and over all pairs. Curves that coincide
needn't slow down, so the change in sharpening rate between two windows of L is measured separately.
"""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np

shared = runpy.run_path(str(Path(__file__).parent.parent / "02-depth-scaling/analyze.py"))
path_width, quantile_width = shared["path_width"], shared["quantile_width"]


def log_width(run, metric, stride):
    """log W [pair, L], without the state after the final LayerNorm."""
    if metric == "endpoint":
        return np.log(quantile_width(run["D"][..., ::stride].astype(np.float64)))[:, :-1]
    speed = run["speed"][..., ::stride].astype(np.float64)
    return np.log(path_width(speed[..., 1:] + speed[..., :-1]))[:, :-1]


def predictions(Y, p, q):
    """Both predictions of Y[q][:, 1:] from the earlier patch p."""
    shift, n = q - p, Y[q].shape[1]
    return dict(distance=Y[p][:, 1:n], position=Y[q][:, :1] + Y[p][:, shift + 1:] - Y[p][:, shift: shift + 1],
                unchanged=np.repeat(Y[q][:, :1], n - 1, 1))


def slowing(y, ids, early, late):
    """Mean drop in log W per block over blocks late[0]..late[1] after the patch, minus the same over early."""
    rate = lambda curve, window: (curve[:, window[0] - 1] - curve[:, window[1]]) / (window[1] - window[0] + 1)
    curve = y[ids].mean(1)
    change = rate(curve, late) - rate(curve, early)
    return dict(early=float(rate(curve, early)[0]), late=float(rate(curve, late)[0]), change=float(change[0]),
                ci=np.percentile(change[1:], [2.5, 97.5]).tolist())


def rmse(error, ids):
    """log RMSE of the geometric-mean curves, pooled over pairs of patches and depths. ids is [resample, pair]."""
    return np.sqrt(np.concatenate([e[ids].mean(1) ** 2 for e in error], 1).mean(1))


def compare(errors, ids):
    """Pooled error of each prediction and the verdict defined in EXPERIMENT.md. ids[0] is the data, the rest resamples."""
    pooled = {m: rmse(e, ids) for m, e in errors.items()}
    worst = {m: max(float(rmse([x], ids[:1])[0]) for x in e) for m, e in errors.items()}
    difference = pooled["distance"] - pooled["position"]
    lo, hi = np.percentile(difference[1:], [2.5, 97.5])
    holds = {m: bool(pooled[m][0] <= 0.10 and worst[m] <= 0.10) for m in ("distance", "position")}
    if holds["distance"] and hi < 0 and difference[0] <= -0.01:
        verdict = "distance (supported)"
    elif holds["position"] and lo > 0 and difference[0] >= 0.01:
        verdict = "position (not supported)"
    elif not any(holds.values()):
        verdict = "neither alone (not supported)"
    else:
        verdict = "not separated (inconclusive)"
    return dict(verdict=verdict, distance_minus_position=dict(value=float(difference[0]), ci=[float(lo), float(hi)]),
                **{m: dict(value=float(e[0]), ci=np.percentile(e[1:], [2.5, 97.5]).tolist(), worst_pair=worst[m])
                   for m, e in pooled.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metric", choices=["path", "endpoint"], default="path")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--early", type=int, nargs=2, default=[5, 12], help="first window of blocks after the patch")
    parser.add_argument("--late", type=int, nargs=2, default=[17, 24], help="second window")
    args = parser.parse_args()

    Y, records = {}, {}
    for path in args.runs:
        run = np.load(path)
        record = json.loads(str(run["record"]))
        assert record["patched_after_block"] not in Y, f"two files patch after block {record['patched_after_block']}"
        Y[record["patched_after_block"]] = log_width(run, args.metric, args.stride)
        records[record["patched_after_block"]] = record
    patches = sorted(Y)
    n = len(Y[patches[0]])
    ids = np.concatenate([np.arange(n)[None], np.random.default_rng(1907).integers(0, n, size=(3000, n))])

    pairs = [(p, q) for p in patches for q in patches if p < q]
    errors = {(p, q): {m: Y[q][:, 1:] - x for m, x in predictions(Y, p, q).items()} for p, q in pairs}

    def pool(chosen):
        return compare({m: [errors[pair][m] for pair in chosen] for m in ("distance", "position", "unchanged")}, ids)

    summary = dict(
        metric=args.metric, stride=args.stride, n_pairs=n, records=records,
        without_block_0=pool([pair for pair in pairs if pair[0] != 0]), all_patches=pool(pairs),
        **({"from_block_0": pool([pair for pair in pairs if pair[0] == 0])} if 0 in patches else {}),
        slowing=dict(early=args.early, late=args.late, **{
            str(p): slowing(Y[p], ids, args.early, args.late) for p in patches if Y[p].shape[1] > args.late[1]}),
        by_pair={f"{p}->{q}": {m: float(rmse([e], ids[:1])[0]) for m, e in errors[p, q].items()} for p, q in pairs},
        geomean_width={p: np.exp(Y[p].mean(0)).tolist() for p in patches},
        geomean_width_ci={p: np.exp(np.percentile(Y[p][ids[1:]].mean(1), [2.5, 97.5], axis=0)).T.tolist() for p in patches},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(summary, indent=1) + "\n")
    np.savez_compressed(f"{args.out}-log-widths.npz", **{f"patch_{p}": y for p, y in Y.items()})
    print(f"[{args.metric}, every {args.stride}]")
    for name in ("without_block_0", "from_block_0", "all_patches"):
        if name in summary:
            c = summary[name]
            print(f"  {name}: {c['verdict']}; " + ", ".join(
                f"{m} {c[m]['value']:.3f} (worst {c[m]['worst_pair']:.3f})" for m in ("distance", "position", "unchanged"))
                + f"; difference {c['distance_minus_position']['value']:+.3f} {np.round(c['distance_minus_position']['ci'], 3)}")
    for p, c in summary["slowing"].items():
        if p.isdigit():
            print(f"  patch {p}: rate {c['early']:.4f} -> {c['late']:.4f}, change {c['change']:+.4f} {np.round(c['ci'], 4)}")
    print("  by pair:", {k: [round(x, 3) for x in v.values()] for k, v in summary["by_pair"].items()})


if __name__ == "__main__":
    main()
