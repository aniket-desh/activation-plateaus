"""Transition widths per pair and depth, and the comparison of depth-scaling laws.

    analyze.py RUN.npz --out results/NAME     writes NAME.json (fits) and NAME-widths.npz (pair x depth widths)

W is the 10-90% width in alpha of the cumulative path length (from the exact speeds); W_D is the same width for the
relative endpoint distance. All fits are ordinary least squares on log W, one per prompt pair, over L >= 1.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SLOPE = {"exponential": None, "power": None, "inverse_sqrt": -0.5, "persistence": 0.0}  # None: fitted


def quantile_width(progress):
    """Width between the first crossings of 0.1 and 0.9 on a uniform alpha grid; progress is [..., alpha]."""
    n = progress.shape[-1]

    def crossing(q):
        j = np.argmax(progress >= q, axis=-1).clip(1, n - 1)[..., None]
        hi = np.take_along_axis(progress, j, -1)
        lo = np.take_along_axis(progress, j - 1, -1)
        return ((j - 1 + (q - lo) / (hi - lo)) / (n - 1))[..., 0]

    return crossing(0.9) - crossing(0.1)


def path_width(segments):
    total = np.cumsum(segments, axis=-1, dtype=np.float64)
    return quantile_width(np.concatenate([0 * total[..., :1], total / total[..., -1:]], -1))


def predictor(model, L):
    return L if model == "exponential" else np.log(L)


def fit(model, L, Y):
    """OLS of Y [pair, depth] on the model's predictor. Returns intercept and slope per pair."""
    x = predictor(model, L)
    slope = SLOPE[model]
    if slope is None:
        slope = ((x - x.mean()) * (Y - Y.mean(1, keepdims=True))).sum(1) / ((x - x.mean()) ** 2).sum()
    slope = np.broadcast_to(slope, len(Y))
    return Y.mean(1) - slope * x.mean(), slope


def residual(model, L_fit, Y_fit, L, Y):
    a, b = fit(model, L_fit, Y_fit)
    if model == "persistence":  # the last fitted depth, carried forward
        a = Y_fit[:, -1]
    return Y - a[:, None] - b[:, None] * predictor(model, L)


def three_parameter_laws(L_fit, Y_fit, L):
    """Predict log W [curve, depth] at L from two three-parameter laws fitted to log W at L_fit.

    Returns {law: (prediction, parameters fitted to the first curve)}.

    shifted_power  A (L + L0)^-beta: grid over L0, least squares for the rest. L0 -> infinity is an exponential.
    floor          A (exp(-kL) + c), which levels off at W = A c: grid over k and c, least squares for A, then refinement.
    """
    Yc, mean = Y_fit - Y_fit.mean(1, keepdims=True), Y_fit.mean(1, keepdims=True)

    L0 = np.concatenate([[0], np.geomspace(0.01, 1e5, 600)])[:, None]
    x = np.log(L_fit + L0)
    xc = x - x.mean(1, keepdims=True)
    slope = Yc @ xc.T / (xc**2).sum(1)  # [curve, L0]
    best = (slope**2 * (xc**2).sum(1)).argmax(1)  # largest explained sum of squares
    b = slope[np.arange(len(Yc)), best][:, None]
    shifted = mean + b * (np.log(L + L0[best]) - x[best].mean(1, keepdims=True))

    k, c = (g.reshape(-1, 1) for g in np.meshgrid(np.geomspace(0.005, 1, 300),
                                                  np.concatenate([[0], np.geomspace(1e-3, 30, 100)])))

    def centered(k, c, L):
        g = np.log(np.exp(-k * L) + c)
        return g - g.mean(1, keepdims=True)

    gc = centered(k, c, L_fit)
    size = (gc**2).sum(1)
    start = np.concatenate([(size - 2 * part @ gc.T).argmin(1) for part in np.array_split(Yc, len(Yc) // 200 + 1)])
    k, c = k[start], c[start]
    # Refine the grid optimum by damped Gauss-Newton, keeping only steps that reduce the error.
    sse, damping = ((Yc - centered(k, c, L_fit)) ** 2).sum(1), np.full(len(Yc), 1e-3)
    for _ in range(60):
        decay = np.exp(-k * L_fit)
        J = np.stack([-L_fit * decay / (decay + c), 1 / (decay + c)], -1)
        J -= J.mean(1, keepdims=True)
        H, r = J.transpose(0, 2, 1) @ J, Yc - centered(k, c, L_fit)
        H = H + damping[:, None, None] * H * np.eye(2)
        step = np.linalg.solve(H, J.transpose(0, 2, 1) @ r[..., None])
        k_new, c_new = np.clip(k + step[:, 0], 1e-4, 3), np.maximum(c + step[:, 1], 0)
        sse_new = ((Yc - centered(k_new, c_new, L_fit)) ** 2).sum(1)
        better = sse_new < sse
        k, c = np.where(better[:, None], k_new, k), np.where(better[:, None], c_new, c)
        sse, damping = np.where(better, sse_new, sse), np.where(better, damping / 5, damping * 5).clip(1e-12, 1e6)
    g = np.log(np.exp(-k * L_fit) + c)
    floor = mean + np.log(np.exp(-k * L) + c) - g.mean(1, keepdims=True)
    return dict(shifted_power=(shifted, dict(L0=float(L0[best[0], 0]), beta=float(-b[0, 0]))),
                floor=(floor, dict(k=float(k[0, 0]), c=float(c[0, 0]))))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def errors(e):
    return dict(geomean=rms(e.mean(0)), pairwise=rms(e))


def interval(samples):
    return np.percentile(samples, [2.5, 97.5]).tolist()


def compare(e, ids):
    """Errors per model, and each model's excess error over the exponential with a bootstrap over pairs."""
    out = {m: errors(e[m]) for m in e}
    for m in e:
        if m == "exponential":
            continue
        out[m]["exponential_wins"] = float(((e["exponential"] ** 2).mean(1) < (e[m] ** 2).mean(1)).mean())
        for kind, rmse in (("geomean", lambda x: np.sqrt((x[ids].mean(1) ** 2).mean(-1))),
                           ("pairwise", lambda x: np.sqrt((x[ids] ** 2).mean((1, 2))))):
            out[m][f"{kind}_minus_exponential_ci"] = interval(rmse(e[m]) - rmse(e["exponential"]))
    return out


def verdict(extrapolation):
    """The criteria of EXPERIMENT.md: every interval of excess error over the exponential must exclude zero."""
    cis = [[extrapolation[m][f"{kind}_minus_exponential_ci"] for kind in ("geomean", "pairwise")]
           for m in ("power", "inverse_sqrt", "persistence")]
    accurate = extrapolation["exponential"]["geomean"] <= 0.10
    if accurate and all(lo > 0 for pair in cis for lo, hi in pair):
        return "supported"
    if not accurate or any(all(hi < 0 for lo, hi in pair) for pair in cis):
        return "not-supported"
    return "inconclusive"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1, help="use every n-th alpha, to test grid resolution")
    parser.add_argument("--metric", choices=["path", "endpoint"], default="path")
    parser.add_argument("--split", type=int, help="last depth used to fit the extrapolation; default: half the depths")
    parser.add_argument("--max-depth", type=int, help="ignore deeper blocks (exploratory)")
    args = parser.parse_args()

    run = np.load(args.run)
    speed, D = run["speed"][..., :: args.stride].astype(np.float64), run["D"][..., :: args.stride].astype(np.float64)
    widths = dict(path=path_width(speed[..., 1:] + speed[..., :-1]), endpoint=quantile_width(D),
                  chord=path_width(run["chord"]))
    W_all = widths[args.metric]
    W, W_ln_f = W_all[:, :-1][:, : args.max_depth and args.max_depth + 1], W_all[:, -1]  # depths 0..n-1, then after the final LayerNorm
    n_pairs, n = len(W), W.shape[1] - 1
    L, Y = np.arange(1, n + 1), np.log(W[:, 1:])
    ids = np.random.default_rng(1907).integers(0, n_pairs, size=(3000, n_pairs))

    exp_a, exp_b = fit("exponential", L, Y)
    pow_a, pow_b = fit("power", L, Y)
    split = args.split or (n + 1) // 2
    early, late = L <= split, L > split

    extrapolation = compare({m: residual(m, L[early], Y[:, early], L[late], Y[:, late]) for m in SLOPE}, ids)

    # Secondary: laws with a third parameter, fitted to the geometric-mean curve only.
    curves = np.concatenate([Y.mean(0, keepdims=True), Y[ids].mean(1)])  # the data, then each bootstrap resample
    target = curves[:, late]
    exp_rmse = np.sqrt((residual("exponential", L[early], curves[:, early], L[late], target) ** 2).mean(1))
    secondary = {}
    for m, (prediction, parameters) in three_parameter_laws(L[early], curves[:, early], L[late]).items():
        late_rmse = np.sqrt(((target - prediction) ** 2).mean(1))
        secondary[m] = dict(geomean=float(late_rmse[0]), **parameters,
                            geomean_minus_exponential_ci=interval((late_rmse - exp_rmse)[1:]))

    # Leave-one-depth-out residuals from the OLS leverage.
    loo = {}
    for m in ("exponential", "power"):
        x = predictor(m, L)
        leverage = 1 / n + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
        loo[m] = residual(m, L, Y, L, Y) / (1 - leverage)

    geo = np.exp(np.log(W).mean(0))
    boot_geo = np.exp(np.log(W)[ids].mean(1))
    summary = dict(
        run=json.loads(str(run["record"])), metric=args.metric, stride=args.stride, n_pairs=n_pairs, n_depths=n,
        geomean_width=geo.tolist(), geomean_width_ci=np.percentile(boot_geo, [2.5, 97.5], axis=0).T.tolist(),
        median_width=np.median(W, 0).tolist(),
        after_final_layernorm=dict(geomean=float(np.exp(np.log(W_ln_f).mean())), median=float(np.median(W_ln_f))),
        fraction_monotone=float((np.diff(W[:, 1:], axis=1) < 0).all(1).mean()),
        verdict=verdict(extrapolation),
        exponential=dict(A=float(np.exp(exp_a.mean())), k=float(-exp_b.mean()), k_ci=interval(-exp_b[ids].mean(1)),
                         k_pair_quantiles=np.percentile(-exp_b, [5, 25, 50, 75, 95]).tolist()),
        power=dict(A=float(np.exp(pow_a.mean())), beta=float(-pow_b.mean()), beta_ci=interval(-pow_b[ids].mean(1))),
        in_sample={m: errors(residual(m, L, Y, L, Y)) for m in ("exponential", "power", "inverse_sqrt")},
        leave_one_depth_out=compare(loo, ids),
        extrapolation=dict(fit_depths=[1, split], test_depths=[split + 1, n], **extrapolation),
        extrapolation_secondary=secondary,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(summary, indent=1) + "\n")
    np.savez_compressed(f"{args.out}-widths.npz", **widths)

    s = summary
    print(f"{args.run.name} [{args.metric}, every {args.stride}]: {s['verdict']}; k={s['exponential']['k']:.5f} {s['exponential']['k_ci']}, "
          f"beta={s['power']['beta']:.5f} {s['power']['beta_ci']}")
    print(" geomean W:", np.round(geo, 4).tolist())
    for name in ("in_sample", "leave_one_depth_out", "extrapolation", "extrapolation_secondary"):
        print(f" {name}:", {m: {k: np.round(v, 4).tolist() for k, v in d.items()}
                            for m, d in s[name].items() if isinstance(d, dict)})


if __name__ == "__main__":
    main()
