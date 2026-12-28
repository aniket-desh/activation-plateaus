# Plateau width tracks word similarity, but GPT-2's own embeddings do it better

**The more similar people judge two nouns to be, the wider and softer the transition between them in GPT-2 Large.** The
correlation over 642 noun pairs is 0.46 (95% interval 0.39 to 0.52), about the same as word2vec's 0.44. Width isn't a good
way to measure similarity, though. The cosine of GPT-2's static token embeddings reaches 0.54 and needs only a dot product,
and width correlates more strongly with how common the words are (−0.67) than with the human ratings.

![Transition width and human similarity](figures/thinking.png)

*Left: each point is a pair of nouns. Right: Spearman correlation of six measures with the human ratings, with 95%
bootstrap intervals over the 642 pairs.*

## Why nouns only

The [first experiment](../01_interpolation) suggested this link with six hand-picked pairs, but it mixed up meaning with
grammar. Its "unrelated" words (big → in, dog → of, car → was) were also a different part of speech, and two of the three don't fit their
sentence. Here both words are always nouns in a context that accepts any noun, so part of speech is held fixed.

The pairs and their ratings (0 to 10) come from [SimLex-999](https://fh295.github.io/simlex.html), keeping the 642 of 666
noun pairs in which both words are single GPT-2 tokens. The context is "She was thinking about the". As in the earlier
experiments, we interpolate between the two last-token activations after the first block and measure the 10–90% width of the
relative distance after the last block. A narrow width means a sharp boundary between two plateaus.

| Pair | Human similarity | Width |
|---|---:|---:|
| people – gun | 0.7 | 0.10 |
| home – state | 2.6 | 0.16 |
| hallway – corridor | 9.3 | 0.82 |
| cottage – cabin | 7.7 | 0.83 |
| business – company | 9.0 | 0.41 |
| sunset – sunrise | 2.5 | 0.82 |

These six were picked as illustrations and include the narrowest (*people–gun*) and the widest (*cottage–cabin*) of the 642.
The last two rows are misses. *Business* and *company* are rated almost the same but have a fairly sharp boundary, while
*sunset* and *sunrise* are rated different but have almost none.

## Does width add anything?

Partial correlations ask how much of the link between width and the ratings is left once another measure is accounted for.

| Accounting for | Width's correlation with the ratings | 95% interval |
|---|---:|---:|
| nothing | 0.46 | 0.39 to 0.52 |
| word2vec | 0.24 | 0.17 to 0.31 |
| word2vec and GPT-2's activations | 0.28 | 0.20 to 0.35 |
| token embeddings (exploratory) | 0.12 | 0.05 to 0.20 |
| all five other measures (exploratory) | 0.19 | 0.12 to 0.27 |
| word frequency (exploratory) | 0.49 | 0.42 to 0.55 |

- **Width carries information that word2vec lacks.** This was fixed as a test in advance, and it passes. The planned
  test doesn't show that width is a better measure than word2vec, however: their correlations differ by 0.01 (−0.04 to 0.07).
- **Much of it is already in the token embeddings.** Width correlates with their cosine at 0.70. In an exploratory
  comparison, the embeddings predict the ratings better than width does, by 0.09 (0.04 to 0.13).
- **Pairs of more common words tend to have sharper boundaries.** This link (−0.67) is stronger than the one with the human
  ratings, and the link with the ratings survives when frequency is accounted for.
- **The link appears early.** The correlation with the ratings is already 0.34 one block after the patch, peaks at 0.48
  about 25 blocks after it, and is 0.46 after the last block.
- **Width follows more than the model's next prediction.** It correlates at 0.48 with how similar the two next-token
  predictions are. That measure matches human ratings poorly (0.21).

The token-embedding tests were added after the 200-pair pilot, once the embeddings turned out to be the strongest measure. The
frequency tests were added later, after we had seen the full results for this context. Frequency is approximated by GPT-2's
token ids, which tend to be lower for more common words.

## Earlier work

Two studies had linked plateaus to meaning by inspecting examples. We found no test against human ratings or word embeddings in
either, though we read the appendices of the second only in summary.
[Janiak et al. (2024)](https://arxiv.org/abs/2409.17113) contrasted three similar and three dissimilar prompt pairs, and
[Jantsch, Li and Ferreira da Silva (2026)](https://www.lesswrong.com/posts/fCABpFSbiFhPN37K9/activation-plateaus-are-the-norm-and-sharpen-with-scale)
sorted the widest transitions by hand. The second study had also reported that more frequent tokens and more different
next-token predictions go with narrower transitions, so those two results here agree with theirs and aren't new.

## How it was checked

- **Context:** "The book is about the" and "He did not mention the" give correlations of 0.46 and 0.45. All three contexts
  are neutral, so this says nothing about contexts that change what a word means.
- **Plan:** the comparisons were [written down](PLAN.md) before any result was looked at, apart from an 8-pair smoke test of the code. The pilot's 200 pairs are part of
  the 642.
- **Plurals:** six pairs contain *people*, which is plural and gives five of the ten narrowest transitions. Without them the
  correlation is still 0.45.
- **Numerics:** for the three words checked in each context, the shared-context shortcut matches ordinary runs to 1e-6. Going from 65 to 257 values of α changes the
  widths of 40 pairs by at most 0.0012.
- **Fact-check:** a separate Claude agent checked this page against the result files and scripts, without rerunning the model.
  It corrected three rounded numbers and narrowed about ten statements.

## What could make plateaus worth using

A static embedding gives a word one vector whatever the sentence, so it can't say that *bank* and *shore* are close in one
sentence and far apart in another. A plateau width can change with the context, although it barely did across the three neutral
ones here. The fair test is a dataset of similarity ratings in context, such as
[CoSimLex](https://arxiv.org/abs/1912.05320), which rates 340 English word pairs in two contexts each. GPT-2's contextual
activations would be the baseline to beat.

## Reproducing

```bash
D=experiments/03-semantic-similarity; R=runs/03-semantic-similarity
uv run $D/make_pairs.py MODEL_DIR        # rebuilds pairs.csv from SimLex-999 and word2vec
uv run $D/measure.py --model-dir MODEL_DIR --context "She was thinking about the" --out $R/thinking.npz   # 5-8 min on 6 CPU threads
uv run $D/analyze.py $R/thinking.npz --out $D/results/thinking
uv run $D/plot.py $D/results/thinking
```

`MODEL_DIR` is a local copy of `openai-community/gpt2-large`. `results/` has every pair's width, rating and cosines.
