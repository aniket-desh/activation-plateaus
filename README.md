# Activation plateaus

How activation plateaus form and sharpen across transformer depth.

## 1. Interpolating between two last words (GPT-2 Large)

![Relative distance against interpolation coefficient](experiments/01_interpolation/figures/interpolation.png)

Each panel compares two prompts that differ only in their last word. We take the last-token residual stream
after the first block for both prompts, $h_A$ and $h_B$, interpolate between them with coefficient $\alpha$, patch
the result back in, and run the remaining 35 blocks. Curves show the relative distance

$$D_L(\alpha) = \frac{\lVert h_L(\alpha)-h_L(0)\rVert}{\lVert h_L(\alpha)-h_L(0)\rVert + \lVert h_L(\alpha)-h_L(1)\rVert}$$

after $L$ further blocks, before the final LayerNorm. The top row changes to an unrelated word and the bottom row to a
similar one. The interpolation is spherical in direction and linear in norm.

For the unrelated words the response sharpens into two plateaus with a narrow boundary: the 10–90% width of $D_L$
falls from 0.80 at the patch to 0.06–0.18 after the last block. For the similar words it only falls to 0.61–0.69.
Linear interpolation gives nearly the same final widths (0.07–0.18 and 0.58–0.69). These are six hand-picked pairs, so
they illustrate the effect and don't estimate how common it is.

The unrelated words here (in, of, was) are also a different part of speech, and two of the three don't fit their sentence, so
this figure can't say whether meaning or grammar makes the boundary sharp. Experiment 3 compares only nouns.

The setup follows [Shinkle and Heimersheim (2025)](https://www.lesswrong.com/posts/WMfSbt7AAcJdHzysB/activation-plateaus-where-and-how-they-emerge),
but uses the unmodified Hugging Face weights and no BOS token.

```bash
uv sync
uv run experiments/01_interpolation/run.py                   # writes results/slerp.npz; uses a GPU if there is one
uv run experiments/01_interpolation/run.py --interp linear   # writes results/linear.npz
uv run experiments/01_interpolation/plot.py                  # writes figures/interpolation.{pdf,png}
```

The run downloads 3.2 GB of weights the first time and then takes about 20 seconds on 4 CPU threads.

## 2. How sharpening scales with depth (GPT-2 Large)

![Transition width against depth](experiments/02-depth-scaling/figures/gpt2-large-slerp-path.png)

Over 128 WikiText-2 prompt pairs, the 10–90% transition width of the path length falls from 0.80 to 0.076 across the 35
blocks after the patch, but the sharpening slows with depth. The exponential law that fits GPT-2 Small's 11 blocks doesn't
predict the later blocks of GPT-2 Large on this measure, and a power law with a shifted origin does much better. All laws are
fitted to the filled points only. The [write-up](experiments/02-depth-scaling/README.md) covers the other measures, one of
which narrowly passes the exponential, and the limits of the result.

## 3. Does plateau width track word similarity? (GPT-2 Large)

![Transition width and human similarity](experiments/03-semantic-similarity/figures/thinking.png)

Partly. Over 642 pairs of nouns with human similarity ratings, more similar pairs have wider transitions (Spearman
correlation 0.46), about as strong a link as word2vec has with the same ratings (0.44). The cosine of GPT-2's static token
embeddings does better (0.54) at almost no cost, and width correlates more strongly with word frequency (−0.67) than with the ratings. The
[write-up](experiments/03-semantic-similarity/README.md) has the tests of what width adds.

## 4. Patch position (planned)

A [sweep over patch positions](experiments/04-patch-position/EXPERIMENT.md) in GPT-2 Large will test whether sharpening follows
the distance from the patch or the position in the model. It has been drafted and tested on GPT-2 Small, and not yet run.

## 5. Truth, meaning or grammar? (GPT-2 Large)

![Arithmetic](experiments/05-truth-and-meaning/figures/math.png)

After "Two plus two equals", *four → five* is as smooth as it is after sums where neither is right, while *four → dog* is sharp.
Across 28 pairs of numbers and 28 pairs of capital cities, whether one word is the true answer has no detectable effect on the transition
width (0.0005 and −0.0009, on widths of about 0.65). The kind of word does matter: *dog → table* is much sharper than *dog → spider*,
though both are nouns equally far from *dog* at the patch. The [write-up](experiments/05-truth-and-meaning/README.md) has the
controls for word frequency and context, and the same test on *river bank* and *savings bank*.
