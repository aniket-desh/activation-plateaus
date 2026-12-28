---
name: 04-patch-position
title: Does sharpening in GPT-2 Large follow distance from the patch or position in the model?
status: draft
gpu: NVIDIA GeForce RTX 4090
count: 1
min_gpu_gb:
hours: 1
budget_usd: 1
disk_gb: 50
data:
secrets:
---

# Does sharpening in GPT-2 Large follow distance from the patch or position in the model?

> The definition of one experiment on a GPU worker. Whoever drives the worker follows it as written and changes it only under "Amendments". Replace every `<fill: ...>`; write "none" where a section doesn't apply.
>
> The block above is the launch contract: `gpu` lists GPU types in order of preference (or use `cpu: 4` for a CPU worker), `min_gpu_gb` skips any listed type with less memory per GPU (leave it empty to allow all), `hours` is the hard time cap, `budget_usd` is the most this may cost, `data` names the tars to unpack from the global volume, and `secrets` names the `.env` entries the job needs. Lists are comma-separated.

## Question

In GPT-2 Large, plateau boundaries keep sharpening over the 35 blocks after a patch at the first block, but each block sharpens less than the one before. Two explanations fit that equally well, because in that experiment the distance from the patch and the position in the model were the same variable. Sharpening may slow with **distance** from the patch, as it would if an already narrow transition is harder to narrow further. Or later blocks may simply sharpen less wherever the patch is (**position**). The two call for different theories: the first is about the dynamics of the transition, the second about how the learned blocks differ.

What is already known: the same sweep was run on GPT-2 Small on a CPU while testing the code (patches after 1, 3, 6 and 9 blocks, 65 alphas). Patches after block 3 and later fall on one curve when plotted against distance, with a pooled error of 0.012. The patch after block 1 sharpens faster than all of them. On that shared curve sharpening speeds up with distance over the 9 blocks available, so in GPT-2 Small distance organises the curves but doesn't slow them. The criteria below were written with those results in hand.

## Hypothesis

Two separate claims:

1. Apart from the patch after the first block, the width depends on the distance from the patch and not on the position of the blocks. It counts against this if the position prediction does better, or if any two of the later curves differ by more than 0.10 in log RMSE.
2. Sharpening slows with distance. It counts against this if the rate doesn't fall between the two windows of distance given below.

## Method

Model, prompt pairs, interpolation and width are those of `experiments/02-depth-scaling`: `openai-community/gpt2-large` at revision `32b71b12589c2f8d625668d2335a01cac3249519`, float32, 128 WikiText-2 pairs, spherical interpolation, exact derivatives, 10-90% width of the normalized path length.

The patch is made after 1, 3, 6, 12, 18, 24 and 30 blocks (`--patch-block` 0, 2, 5, 11, 17, 23, 29), on 2,049 values of alpha. The width is measured after every later block, before the final LayerNorm.

Each earlier patch p predicts each later patch q, with nothing fitted. Write W_p(L) for the width L blocks after a patch at block p:

- **distance:** W_q(L) = W_p(L);
- **position:** W_q(L) = W_q(0) W_p(q - p + L) / W_p(q - p), so each block multiplies the width by the same factor wherever the patch was.

- **unchanged (baseline):** W_q(L) = W_q(0).

The error of each prediction is the RMSE of the log geometric-mean width over 128 pairs, pooled over the chosen (p, q) and all L >= 1. Intervals come from 3,000 bootstrap resamples of pairs (seed 1907), with the same resample used for every patch. There are three pools: the 15 pairs of patches without block 0 (the main test), the 6 predictions from block 0, and all 21.

**Slowing** is measured separately. The rate is the mean drop in log geometric-mean width per block. Its change is the rate over L = 17-24 minus the rate over L = 5-12, for the four patches that reach L = 24 (after 1, 3, 6 and 12 blocks). `analyze.py` holds the whole analysis.

## Inputs

`experiments/02-depth-scaling/run.py` and `pairs.json`, at the commit that also contains this definition (the `--patch-block` option was added with it). `experiments/02-depth-scaling/results/gpt2-large-slerp-path-widths.npz`, for the comparison with the earlier run. All are in the repository. The worker downloads the weights (3.2 GB) from Hugging Face, so no tar or secret is needed.

## Commands

```bash
# 1. the sweep; each run saves its own file
set -euo pipefail; R=runs/04-patch-position
for p in 0 2 5 11 17 23 29; do
  uv run experiments/02-depth-scaling/run.py --patch-block $p --n-alpha 2049 --out $R/patch-$p.npz
done
# 2. gates (a failed file is moved to runs/04-patch-position/failed/ before this is repeated)
uv run $EXP_DIR/check.py runs/04-patch-position/patch-*.npz
```

Then, on the coordinator after `orch finish`:

```bash
R=runs/04-patch-position; E=experiments/04-patch-position
uv run $E/analyze.py $R/patch-*.npz --metric path --out $E/results/gpt2-large-path
uv run $E/analyze.py $R/patch-*.npz --metric endpoint --out $E/results/gpt2-large-endpoint
uv run $E/plot.py $E/results/gpt2-large-path.json
```

## Expected outputs

Seven `.npz` files in `runs/04-patch-position/` (not in git), about 0.8 GB in total. `analyze.py` writes the widths and errors to `results/` in this folder, and `plot.py` one figure to `figures/`. All of those are small and committed, with a `README.md`.

## Controls

- **GPT-2 Small pilot (done, CPU):** patching after the third block on the first 64 pairs gives k = 0.05264 and beta = 0.18706 from chord lengths, the pilot's values to all five decimals (0.05266 and 0.18711 from exact speeds). Patching after the first block gives results identical to the depth-scaling run.
- **Known causes (done, `check_analysis.py`, output in `results/check_analysis.txt`):** on made-up widths, the analysis returns "distance" when only distance matters, whether sharpening slows or speeds up, "position" when only position does, and "neither alone" for mixtures with 20% or 50% position. The rate change has the right sign in each case.
- **Endpoints:** patching in alpha = 0 or 1 must reproduce the ordinary run of that prompt after every block. `check.py` enforces it.
- **Repeat of a known case:** the patch after the first block must give the depth-scaling run's widths, within the grid tolerance. `check.py` enforces it.

## Success and failure criteria

Judged on the path-length width, over the 15 pairs of patches that leave out block 0. A prediction "holds" if its pooled log RMSE and its error on every single (p, q) are at most 0.10. "Beats" means a pooled error lower by at least 0.01, with a 95% interval of the difference that excludes zero.

| `analyze.py` prints | Condition | Record as |
|---|---|---|
| distance | the distance prediction holds and beats position | `supported` |
| position | the position prediction holds and beats distance | `not-supported` |
| neither alone | neither prediction holds | `not-supported` |
| not separated | anything else | `inconclusive` |

What the write-up may say:

- "Supported" covers patches after block 3 and later only. If the predictions from block 0 don't also give "distance", the headline says that distance does not explain the earlier depth-scaling curve, which was patched after block 1.
- "Sharpening slows with distance" needs the verdict "distance" and a rate change below zero, with an interval that excludes zero, for each of the patches after 3, 6 and 12 blocks. If the curves coincide but don't slow, the headline says so.
- A pass leaves room for a modest effect of position: 20% position fails these criteria on made-up data, but smaller shares may not.
- Distance and the current width of the transition move together here, so a verdict for distance doesn't separate them.
- The errors from block 0, of every single (p, q) and of the unchanged baseline are all reported. So is the same analysis with the endpoint-distance width. If that gives a different verdict, the headline says that the result depends on the width definition.

**Run failed:** non-finite values, or more than one of the six main patch positions still failing its gates after the fix below. With one position missing, the verdict comes from the other five and the write-up says which is missing. Any claim above that needs a missing patch is not made. The gates need a relative endpoint error of at most 1e-5, and differences in log width with median at most 0.01 and 95th percentile at most 0.05, both between the full alpha grid and every second point and, for block 0, against the earlier run.

## Time and cost

About 5 minutes of setup and downloading, and about 5 minutes of compute: the earlier experiment took 39 s for 128 pairs at 1,025 alphas and 35 blocks on this GPU, and these seven runs add up to 4.5 times as many blocks, with twice the alphas. The earlier worker was up for 8 minutes and cost $0.12, so $0.15-0.30 is expected at $0.89/hr. The hard limits are 1 hour and $1. One process runs at a time, using under 12 GB of GPU memory.

## If something fails

- **A grid gate fails for patch P:** `mkdir -p runs/04-patch-position/failed`, move `patch-P.npz` there, rerun with `--n-alpha 4097 --out runs/04-patch-position/patch-P.npz`, and repeat the gates. `analyze.py` refuses two files for one patch.
- **An endpoint gate fails for patch P:** the same, with `--dtype float64` in place of the finer grid.
- **The comparison with the earlier run fails for block 0 while its other gates pass:** stop and report. It would mean that the two experiments don't measure the same thing, so the result is recorded as `failed`.
- **Less than 15 minutes left before the cap:** start no more reruns. A position that still fails counts as missing.
- **Any run that errors:** the loop stops there. After the fix, run that position and then the ones that haven't run yet.
- **Out of memory:** rerun that position with `--n-alpha 1025` and report it.
- **Download error:** retry up to three times. **An error in this folder's scripts:** fix it, record it under Amendments, and rerun. **An error in `experiments/02-depth-scaling/run.py`:** stop and report, because it is shared with the earlier experiment.
- **What survives a stop:** each run saves its file when it ends, so a stopped worker loses at most the run in progress.
- **No RTX 4090 in stock:** retry for up to 30 minutes, then stop. Another GPU type, more than 1 hour or more than $1 needs the user.

## Fixed rules

The pairs, the seven patch positions, the predictions, the three pools and which one is the main test, the two windows for slowing, the width definition, the 0.10 limit and 0.01 margin, the gates and the criteria above. Any other analysis, such as a model in which both distance and position matter, is reported as exploratory.

## Questions asked before launch

Whether to run this sweep on one RTX 4090 with a one-hour cap and a $1 limit: **not yet answered.** Before approving, whoever approves this replaces this line with the user's answer. Until then this definition stays a draft.

## Review

By the `experiment-reviewer` agent, on the draft. All findings were accepted.

- **P0, the criteria could report "slows with distance" when it doesn't:** they only tested whether the curves coincide. Added the rate change between two fixed windows and a rule for the headline.
- **P1, the main test leaves out the only curve where slowing had been seen:** "supported" is now limited to later patches, with a rule for the first one.
- **P1, the 0.10 limit let a real position effect through:** every single (p, q) must now be within 0.10, with a margin of 0.01, and an unchanged-width baseline is reported.
- **P1, a rerun's file could be ignored in favour of the failed one:** failed files are moved away, and the analysis refuses duplicates.
- **P1, no rule for a missing patch position:** one may be missing. Block 0 is now excluded by number and not as "the earliest file".
- **P1, the run depended on an uncommitted change to `run.py`:** committed with this definition, with a rule for errors in it.
- **P2:** the repeat of the known case is now a gate, the synthetic check is saved, verdicts are mapped to results, and the pilot agreement is stated exactly.

Re-check of the revision: ready to run once the user says yes. Three gaps in the failure rules (a claim whose patch is missing, what to record if block 0 disagrees with the earlier run, and what to do after one run errors) were then filled.

## Amendments

None.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

Not run yet. Afterwards: one line per criterion with what was observed, the cost and runtime against the budget, and a link to the write-up. The write-up holds the detail; don't repeat it here.
