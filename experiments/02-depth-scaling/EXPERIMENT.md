---
name: 02-depth-scaling
title: Does GPT-2 Large sharpen exponentially over 35 blocks?
status: done
gpu: NVIDIA GeForce RTX 4090
count: 1
min_gpu_gb:
hours: 1
budget_usd: 1
disk_gb: 50
data:
secrets:
approved_utc: 2026-12-26T10:49:49Z
result: not-supported
finished_utc: 2026-12-26T11:02:03Z
writeup: experiments/02-depth-scaling/README.md
---

# Does GPT-2 Large sharpen exponentially over 35 blocks?

> The definition of one experiment on a GPU worker. Whoever drives the worker follows it as written and changes it only under "Amendments". Replace every `<fill: ...>`; write "none" where a section doesn't apply.
>
> The block above is the launch contract: `gpu` lists GPU types in order of preference (or use `cpu: 4` for a CPU worker), `min_gpu_gb` skips any listed type with less memory per GPU (leave it empty to allow all), `hours` is the hard time cap, `budget_usd` is the most this may cost, `data` names the tars to unpack from the global volume, and `secrets` names the `.env` entries the job needs. Lists are comma-separated.

## Question

Over the 11 blocks after the patch in GPT-2 Small, the transition width of a residual-stream interpolation decays exponentially with depth and an inverse square root fits badly. Eleven depths can't separate these laws well. GPT-2 Large gives 35 depths on the same prompts, so it tests whether the exponential law extends to a deeper model.

What was already known when the criteria were written: experiment 01 had measured the endpoint-distance width for six hand-picked pairs at all 35 depths of this model. Three pairs with similar words level off near 0.6 from about L = 10, while three with unrelated words keep sharpening. On those six pairs the exponential misses the 0.10 limit below, on the other metric and a coarser grid. Pairs can therefore differ in kind, and a geometric mean may average decaying and saturated ones.

## Hypothesis

W(L) = A exp(-kL) predicts the later depths from the earlier ones better than a free power law or A L^(-1/2). It counts against this if either alternative predicts better, if a constant width does, or if the exponential misses the held-out geometric-mean curve by more than 10%.

## Method

Model: `openai-community/gpt2-large` at revision `32b71b12589c2f8d625668d2335a01cac3249519`, unmodified weights, 36 blocks, no BOS token.

For each prompt pair, take the last-token residual streams after block 0, h_A and h_B. Interpolate with `slerp` (direction at constant angular speed, norm linear) on a uniform grid of 257 values of alpha, in float64, then propagate in float32 through blocks 1-35. `torch.func.jvp` gives the exact derivative of h_L with respect to alpha. L = 1..35 counts blocks after the patch, all measured before the final LayerNorm; the state after the final LayerNorm is saved separately and is not a depth.

W is the 10-90% width in alpha of the normalized cumulative path length, computed per pair and depth from the speeds by the trapezoid rule. Fits are least squares on log W, one per pair: exponential, free power law and fixed exponent -1/2. The main test fits L = 1-18 and predicts L = 19-35. Confidence intervals are percentile intervals from 3,000 bootstrap resamples of prompt pairs (seed 1907). `analyze.py` holds the whole analysis.

Two secondary laws are fitted to the geometric-mean curve only, on the same split: a shifted power law A (L + L0)^-beta and an exponential with a floor, W_inf + A exp(-kL). Each has one parameter more than the exponential. The fits are grid searches, accurate to better than 0.005 in held-out log RMSE on synthetic curves. A secondary win therefore needs a difference of at least 0.01 as well as an interval that excludes zero.

## Inputs

`pairs.json`: the 128 WikiText-2 pairs of the GPT-2 Small pilot, rebuilt by `sample_pairs.py` and matched to the pilot's checksum. Each has 15 shared tokens, then the natural next word (A) or a word drawn at random from the corpus (B). The worker downloads the weights (3.2 GB) from Hugging Face, so no tar or secret is needed.

## Commands

```bash
# 1. primary run
set -euo pipefail; uv run $EXP_DIR/run.py --out runs/02-depth-scaling/gpt2-large-slerp.npz
# 2. checks: finer grid, float64, linear interpolation
set -euo pipefail; R=runs/02-depth-scaling
uv run $EXP_DIR/run.py --n-pairs 16 --n-alpha 1025 --out $R/gpt2-large-slerp-1025.npz
uv run $EXP_DIR/run.py --n-pairs 16 --dtype float64 --out $R/gpt2-large-slerp-f64.npz
uv run $EXP_DIR/run.py --interp linear --out $R/gpt2-large-linear.npz
# 3. gates: grid and precision
R=runs/02-depth-scaling; uv run $EXP_DIR/check.py $R/gpt2-large-slerp.npz $R/gpt2-large-slerp-1025.npz $R/gpt2-large-slerp-f64.npz
```

Then, on the coordinator, `analyze.py` on the slerp and linear runs with `--metric path` and `--metric endpoint`.

## Expected outputs

Four `.npz` files in `runs/02-depth-scaling/` (not in git; about 60 MB in total) with the speeds, chord lengths and endpoint distances per pair, depth and alpha. `analyze.py` then writes the widths and fits to `results/` in this folder, which are small and committed.

## Controls

- **Pilot reproduction (done, on the coordinator's CPU):** the same code on GPT-2 Small gives the pilot's geometric-mean and median widths at every depth to 5e-6, and its k, beta, intervals and errors to the digits reported.
- **Derivatives (done, `check_derivatives.py`, output in `results/check_derivatives.txt`):** on GPT-2 Large, the exact derivatives match central differences to 2.3e-7 in float64 (step 1e-7), and the float32 forward pass matches Hugging Face's to 4.1e-7.
- **Endpoints:** every run checks that patching in alpha = 0 or 1 reproduces the ordinary run of that prompt at every depth. `check.py` enforces it for the slerp runs; for the linear run, read `max_relative_endpoint_error` in its printed record.
- **Persistence baseline:** the width at L = 18 carried forward unchanged. A decay law that can't beat it hasn't predicted anything.
- **Linear interpolation, and the endpoint-distance width,** to see whether the answer depends on the path or the metric.

## Success and failure criteria

Judged on the slerp run with the path-length width, fitting L = 1-18 and predicting L = 19-35. "Beats" means that the 95% bootstrap interval of the difference in log RMSE excludes zero, for both the geometric-mean curve and the pairwise errors.

- **Supported:** the exponential beats the free power law, the inverse square root and persistence, and its log RMSE on the held-out geometric-mean curve is at most 0.10.
- **Not supported:** one of those three beats the exponential, or the exponential's held-out log RMSE is above 0.10.
- **Inconclusive:** anything else.
- **Run failed:** non-finite values, or a gate in step 3 that still fails after the fix below. The gates need a relative endpoint error of at most 1e-5, width differences with median at most 1e-3 and 95th percentile at most 5e-3, and differences in log width over L = 19-35 with median at most 0.01 and 95th percentile at most 0.05.

"Supported" means better than laws whose origin is fixed at the patch, and no more than that. Saying that the decay is exponential **rather than algebraic** also needs the exponential to beat the shifted power law on the held-out geometric-mean curve, with the interval excluding zero and a difference of at least 0.01. If the floor law beats the exponential in the same sense, the write-up says that the width levels off.

The verdict comes from slerp with the path-length width. The same criteria are applied to the other three combinations of interpolation and metric, and if any gives a different verdict, the headline says the result is specific to the metric or path. The write-up reports the spread of k over pairs and the fraction of pairs on which the exponential wins.

## Time and cost

About 10 minutes of setup and downloading and a few minutes of compute, so roughly $0.20-0.30 at $0.89/hr. The hard limits are 1 hour and $1. The compute estimate is from operation counts, not a timing: GPT-2 Small took 54 s for 65 alphas on 6 CPU threads, and the primary run is about 35 times that work. One process runs at a time, using under 10 GB of GPU memory.

## If something fails

- **Grid gate fails:** run the primary on all pairs with `--n-alpha 1025 --out runs/02-depth-scaling/gpt2-large-slerp-1025-full.npz`, if at least 15 minutes remain, and use it instead. Then run `analyze.py` on it with and without `--stride 2` and compare the two `-widths.npz` files inline, under the same tolerances.
- **Endpoint or precision gate fails:** run the primary in float64 to `gpt2-large-slerp-f64-full.npz` and use it instead.
- **Out of memory:** use `--n-alpha 129` for the 1025 or float64 checks only, and report it.
- **Download or code error:** fix, record under Amendments, and rerun. A run writes its file only at the end, so a stopped run is lost, but each takes minutes.
- **No RTX 4090 in stock:** stop and ask before using another GPU. Going over 1 hour or $1 also needs the user.

## Fixed rules

The pairs, the 1-18 / 19-35 split, the laws, the width definition, the gate tolerances and the criteria above. Any other analysis is reported as exploratory.

## Questions asked before launch

Whether to run this on one RTX 4090 with a one-hour cap. The user said to go ahead (2026-12-26).

## Review

By the `experiment-reviewer` agent, before launch. No P0.

- **P1, only unshifted power laws were tested:** added the shifted power law and the floor law as secondary comparisons, and limited what "supported" may claim.
- **P1, no rule for disagreement between metrics or paths:** added one.
- **P1, experiment 01's results on this model weren't disclosed:** added under Question.
- **P2, gate tolerance was absolute only:** added a log-width gate over the held-out depths.
- **P2, endpoint error wasn't enforced:** `check.py` now fails on it, with a float64 fallback.
- **P2, the grid fallback was underspecified:** it now has a file name and its own check, and one failed gate no longer hides another.
- **P2, the derivative check had no script:** saved as `check_derivatives.py` with its output.

Re-check of the revision: ready to run. Its new P2, that the secondary fits' grid error could create a false win, was fixed with a finer grid, a minimum difference and saved parameters. Three wording points were also fixed.

## Amendments

- **2026-12-26, about 10:55 UTC, before looking at any widths:** the grid gate failed. Against 1,025 alphas on 16 pairs, the 257-alpha run's late log widths differ by 0.082 at the 95th percentile, over the 0.05 limit. As planned above, the primary is rerun on all pairs with 1,025 alphas and replaces the 257-alpha run. The linear run is also repeated with 1,025 alphas (`gpt2-large-linear-1025-full.npz`), because it has the same problem.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

**Not supported.** The write-up is in [README.md](README.md).

- **Held-out error at most 0.10:** not met. It was 0.544 on the main measure (slerp, path width).
- **Exponential beats the three laws:** not met. The free power law beats it (0.357).
- **Other combinations:** linear with path width and slerp with endpoint width also give "not supported". Linear with endpoint width gives "supported" (0.094).
- **Gates:** the grid gate failed at 257 alphas. The reruns at 1,025 alphas pass, and so do the precision and endpoint gates.
- **Cost:** $0.12 of the $1 limit, with the worker up for about 8 minutes of the 1-hour cap.
