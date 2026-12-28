# Plan, fixed before any width was computed on these pairs

**Question.** Does the width of an activation-plateau transition track how similar two words mean, and does it add anything over word2vec?

The first experiment suggested yes from six hand-picked pairs, but its "unrelated" words (big → in, dog → of, car → was) were also a different part of speech and ungrammatical in context. Meaning and grammar were mixed up. Here both words are always nouns and the context accepts any noun, so grammar is held fixed.

**Data.** The noun pairs of SimLex-999 whose words are both single GPT-2 tokens (642 of 666), with human similarity ratings from 0 to 10. SimLex rates similarity, not association: *coast–shore* is high and *clothes–closet* is low.

**Model and measurement.** GPT-2 Large, float32. For each pair, spherical interpolation between the last-token residual streams after block 0, on 65 values of alpha, then blocks 1–35. Width is the 10–90% width of the relative endpoint distance, after every block. The main width is the one after the last block, before the final LayerNorm.

**Contexts.** "She was thinking about the", "The book is about the", "He did not mention the". The first is used for a pilot on 200 random pairs (seed 0). If that runs cleanly, all 642 pairs are run in all three contexts, whatever the pilot's correlations are. The headline numbers come from the full set in the first context; the other two test whether they depend on the context.

**Comparisons.** Spearman correlation with the human rating, for:

- (a) the width after the last block;
- (b) cosine of the word2vec vectors (google-news-300);
- (c) cosine of GPT-2 Large's static token embeddings;
- (d) cosine of the last-token residual streams at the patch, and after the last block;
- (e) minus the Jensen-Shannon divergence between the two next-token distributions.

Then the partial Spearman correlation of width with the rating, given (b) alone, given both cosines in (d), and given (b) and (d) together. All intervals are 95% percentile bootstraps over pairs (3,000 resamples, seed 1907).

**How the result will be read.**

- *Width tracks similarity* if the interval for (a) is above zero.
- *Width adds something over word2vec* if the partial correlation given (b) has an interval above zero.
- *Width adds something over simply comparing GPT-2's activations* if the partial correlation given (b) and (d) has an interval above zero.
- *Width is a better similarity measure than word2vec* only if the interval for the difference in correlations, (a) minus (b), is above zero.

**Secondary.** The correlation of width with (e), which asks whether plateaus follow what the model predicts next rather than what the words mean. The correlation of width with the rating at every depth. Anything else is exploratory and will be labelled so.
