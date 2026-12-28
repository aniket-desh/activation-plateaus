# Do plateau boundaries follow truth, meaning or grammar? (GPT-2 Large)

They follow the kind of word, and not whether the sentence is true. Moving from *four* to *five* is equally smooth whether or not
one of them is the right answer, while moving from *four* to *dog* is sharp. Grammar alone doesn't explain it, because *dog* to *table* is sharp too and
both are nouns. Swapping an animal for an object is about as sharp in a neutral sentence as in one that calls for an animal.

The method is that of [experiment 1](../../README.md): interpolate the residual stream after the first block, run the other 35 blocks,
and plot the relative distance to the two endpoints. Width is the 10–90% width of that curve after the last block, from 0.8
(nearly straight) down to 0 (a step). One model, one patch position, single-token words.

## Arithmetic

![Arithmetic](figures/math.png)

In the top row, *four* is right in the first column, *five* in the second, and neither in the third. The widths are 0.62, 0.65 and
0.63. *Four → nine* gives 0.61–0.63 and *four → dog* gives 0.17–0.18.

To test this beyond one pair, we used all 28 pairs of number words from *two* to *nine* after seven sums, and compared
each pair's width when one word is the answer with its width when neither is. The same words are compared, so the angle at the patch is
nearly fixed too (it shifts by 0.1° for sums and 0.2° for the capitals below).

GPT-2 Large is poor at arithmetic: among the words *one* to *nine* it ranks the right one first for only 7 of 36 small
sums written this way. We used those seven, and some may be right by luck. Capitals are a fairer test, because it ranks the
right one first for all eight countries used.

| | Pairs × contexts | Effect of one word being true on width | Middle 95% when answers are reassigned at random | p |
|---|---:|---:|---:|---:|
| Sums | 28 × 7 | 0.0005 | −0.011 to 0.019 | 0.95 |
| Capitals | 28 × 8 | −0.0009 | −0.007 to 0.006 | 0.77 |

![Matched comparisons](figures/matched.png)

Each dot is one word pair, and on the diagonal the context makes no difference. The nouns panel uses the frequency-matched lists
described below. In the first two panels, differences between contexts that affect all pairs alike have been removed.

## Meaning, with part of speech fixed

![Animals and other nouns](figures/animals.png)

*Of* is the only word here that isn't a noun, but *table* (0.29) and *democracy* (0.24) are already much sharper than *cat* (0.61), *whale*
(0.54) and *spider* (0.51). *Table* and *spider* are equally far from *dog* at the patch (68°), so the angle doesn't explain it.

We repeated this with six mammals as the first word and six second words of each kind, in a sentence that calls for an
animal and in a neutral one ("She was thinking about the"). The first lists had a flaw: the objects and abstractions were mostly more common words
than the animals, and [experiment 3](../03-semantic-similarity/README.md) showed that common words give narrower transitions. We therefore added
lists matched to the animals by token id, a stand-in for frequency.

| Second word | Angle at patch | Width, animal sentence | Width, neutral sentence |
|---|---:|---:|---:|
| Another of the six mammals | 59° | 0.61 | 0.58 |
| Other animal | 67° | 0.57 | 0.59 |
| Object, common | 67° | 0.36 | 0.37 |
| Object, as rare as the animals | 72° | 0.44 | 0.50 |
| Abstraction, common | 72° | 0.30 | 0.28 |
| Abstraction, as rare as the animals | 75° | 0.42 | 0.36 |

- **Kind of word matters.** With frequency matched, the gap to other animals is 0.09–0.23. In both sentences and for both kinds, every one
  of the six animals is wider than every one of the six matched words (exact p = 0.002, the smallest this test can give).
- **Frequency matters too.** Matching it shrinks the gap by 26–59%. The angle at the patch explains 7% of the variance in
  width; adding frequency takes that to 72–75%, and adding the kind of word to 84–92%. With the angle after the last block included as well,
  kind still adds 4–8 points.
- **Violating the sentence isn't what makes it sharp.** If it were, the gap would open up only in the animal sentence. For matched objects it is somewhat
  larger there (0.13 against 0.09), and for matched abstractions it is smaller (0.14 against 0.23).

## Same last word, different sentence

![Same last word](figures/same-last-word.png)

Here an earlier word changes, so we interpolate every position from that word onward and read the curve at the last token.
*River bank → savings bank* is sharp (0.25) and *river bank → lake bank* isn't (0.72), but that isn't evidence about the two
senses of *bank*. The same swap before words without that ambiguity gives 0.29 (*plan*), 0.33 (*project*), 0.43 (*office*) and 0.55
(*report*), against 0.69–0.74 for *lake*. *River → savings* is a jump between kinds of word, and it carries over to the next token.

Changing the sum or the country under a fixed answer gives 0.72 and 0.56 when the truth flips (top row) and 0.63 and 0.73 when both prompts are false
(bottom row). The two examples point in opposite directions, and with one pair each they show nothing about truth.

## Checks and limits

- Patching in either endpoint reproduces the ordinary run of that prompt to a relative error of 1.4e-6 or less at every depth.
- The curves script uses the Hugging Face model and the matched script uses the separate implementation from experiment 2. On the pairs checked in both
  they agree to 1.1e-6. *Dog → cat* and *dog → of* repeat experiment 1 exactly.
- The matched sets use 33 values of α. On experiment 3's pairs, that changes widths by 0.008 at most compared with 65.
- The matched nouns were added after seeing the first result. They were picked by token id before their widths were measured. Matched objects still start 4° further away
  than the animals and matched abstractions 7°.
- *Lamp* is in both object lists and is counted once in the variance figures.
- The truth result covers simple facts at the token that completes them. The model may only work out that a statement is false at later tokens, which we didn't test.

## Reproduce

```bash
for f in math animals same-last-word bank-control; do uv run examples.py $f; done
for s in numbers capitals nouns rare-nouns; do uv run matched.py $s --model-dir <local gpt2-large>; done
uv run analyze.py   # writes results/summary.json
uv run plot.py
```

Everything runs on a CPU in several minutes.
