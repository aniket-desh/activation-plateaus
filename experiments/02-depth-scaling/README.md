# Sharpening in GPT-2 Large slows with depth

**The exponential law found in GPT-2 Small does not extend to GPT-2 Large on the main width measure.** Fitted to the
first 18 blocks after the patch, an exponential misses the average width over the next 17 blocks by 0.54 in log RMSE,
well over the limit of 0.10 set before the run. A power law with a shifted origin misses by 0.06. The result depends
on the measure: a different width definition combined with linear interpolation narrowly passes the exponential criteria.

![Transition width against depth](figures/gpt2-large-slerp-path.png)

*Transition width in GPT-2 Large on semi-log (left) and log-log (right) axes. Points are geometric means over 128 prompt
pairs with 95% bootstrap intervals. Every law is fitted to the filled points only; dashed lines are predictions for the
open points.*

## What was measured

Each pair of prompts shares 15 tokens of WikiText-2 text and differs in the next word. One ends in the natural word and
the other in a word drawn at random from the corpus, so the second is often ungrammatical:

> from the city, took his family to a place of safety and attempted to **join** / **Three**

We take the last-token residual stream after the first block for both prompts, move from one to the other as a
coefficient α goes from 0 to 1, and run each point through the remaining 35 blocks. The transition width is the range of α
containing the middle 80% of the path that the output travels. It is 0.8 for a uniform response and 0 for a perfect step.
The path length is computed from exact derivatives.

## Results

The average width falls from 0.80 at the patch to 0.076 after 35 blocks (95% interval 0.068 to 0.086). The rate of
sharpening falls too, from 0.114 per block over blocks 1–8 to 0.034 over blocks 27–35. A constant rate is what an
exponential law requires.

Errors in predicting blocks 19–35 from blocks 1–18, as log RMSE of the average curve:

| Law | Spherical, path width (main) | Linear, path width | Spherical, endpoint width | Linear, endpoint width |
|---|---:|---:|---:|---:|
| Exponential | 0.544 | 0.555 | 0.219 | **0.094** |
| Power law | 0.357 | 0.397 | 0.375 | 0.468 |
| Inverse square root | 0.457 | 0.527 | 0.234 | 0.284 |
| No further change | 0.468 | 0.502 | 0.434 | 0.498 |
| Shifted power law | **0.058** | **0.086** | **0.123** | 0.135 |
| Exponential with a floor | 0.237 | 0.231 | 0.266 | 0.239 |
| Verdict on the exponential | not supported | not supported | not supported | supported |

The endpoint width uses the relative distance to the two endpoints instead of the path length. The last two laws have one
more parameter than the exponential and were secondary comparisons, chosen before the run.

- **The exponential fails on the main measure.** The unshifted power law predicts better, by 0.19 in log RMSE of the
  average curve (95% interval 0.06 to 0.33). The exponential beats it on only 42% of individual pairs.
- **The one pass is narrow.** With linear interpolation and the endpoint width, the exponential's error is 0.094 (95%
  interval 0.058 to 0.134) against the limit of 0.10, and it can't be told apart from the shifted power law there.
- **The shifted power law, A (L + L₀)^-β, predicts best on three of the four measures.** Its advantage over the
  exponential excludes zero on those three. Its parameters are poorly pinned down: L₀ = 10.6 and β = 1.72 when fitted
  to 18 blocks, but L₀ = 42 and β = 5.1 when fitted to 6. It describes the curve and does not establish an exponent.
- **The width hasn't levelled off.** An exponential with a floor also beats the plain exponential on the main measure,
  which by our rule would mean levelling off. We don't conclude that, because its fitted floor is 0.11 and the measured
  width goes on falling to 0.076.
- **Different exponential rates across pairs can't explain the curvature.** If every pair decayed exponentially at its own
  rate, the geometric mean would be exactly exponential. The average could still mix pairs that level off with pairs that
  keep sharpening.
- **Pairs vary widely.** After the last block, the middle half of the pairs have widths between 0.046 and 0.125.
  Exponential rates fitted to all 35 blocks have a median of 0.066 per block, with the middle half between 0.047 and 0.076.

**Exploratory, chosen after seeing the result:** GPT-2 Small has only 11 blocks after the patch. Over the first 11 blocks of
GPT-2 Large, the exponential predicts blocks 7–11 from blocks 1–6 with an error of 0.040, against 0.015 in GPT-2 Small.
The shifted power law's error there is 0.019, a difference whose interval includes zero, so 11 blocks don't separate these
laws in GPT-2 Large. The exponential in GPT-2 Small may be the early part of a curve that slows down later, but this run
can't confirm that.

## How it was checked

- **The code reproduces the GPT-2 Small pilot.** Average and median widths match at every depth to 5e-6, along with the fitted rates.
- **The interpolation grid was too coarse at first, and this was fixed.** With 257 values of α, widths at blocks 19–35
  failed the tolerance on a 16-pair check: the 95th percentile of the change in log width was 0.082, against a limit of
  0.05. Both runs were repeated with 1,025 values, which pass the same tolerance against their own half-resolution grid.
  All GPT-2 Large widths and fits above use 1,025.
- **Derivatives and forward pass.** On two pairs at six values of α, exact derivatives match finite differences to 2.3e-7 in
  float64. On three prompts, the forward pass matches Hugging Face's to 4.1e-7. Rerunning 16 spherical pairs in float64 on
  the 257-value grid changes no width by more than 1.2e-6.
- **An independent fact-check of this page** against the result files narrowed six statements and added the caveats on the
  narrow pass, the floor law and what was known beforehand.

When the 0.10 limit was set, we already knew that the exponential missed it on six hand-picked pairs from
[the first experiment](../01_interpolation), measured with the endpoint width.

## Not yet checked

- **Depth or position?** The patch is always after the first block, so blocks since the patch and position in the model are
  the same variable here. Patching after later blocks would show whether sharpening slows with elapsed depth or because
  later blocks sharpen less. In the GPT-2 Small pilot, patching after the third block gave a lower rate (0.053 against
  0.076), which suggests that position matters. This would take a few minutes of GPU time.
- **Word plausibility.** The random words are often ungrammatical, and the sharpening law may differ for plausible ones.
- **Other models.** This is one trained model. The intervals cover the choice of prompts only.

## Reproducing

```bash
D=experiments/02-depth-scaling; R=runs/02-depth-scaling
uv run $D/run.py --n-alpha 1025 --out $R/gpt2-large-slerp-1025-full.npz                    # 40 s on an RTX 4090
uv run $D/run.py --n-alpha 1025 --interp linear --out $R/gpt2-large-linear-1025-full.npz
uv run $D/analyze.py $R/gpt2-large-slerp-1025-full.npz --metric path --out $D/results/gpt2-large-slerp-path
uv run $D/plot.py $D/results/gpt2-large-slerp-path.json
```

[EXPERIMENT.md](EXPERIMENT.md) has the criteria fixed before the run, the review and the one amendment.
`results/` holds the widths for every pair and depth. The raw speeds (230 MB) are not in the repository.
