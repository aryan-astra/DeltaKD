# How many mistakes could a second pass fix?

This is an exploratory analysis proposed while the [main test](ROBUSTNESS.md) was running remotely. The primary scoring rule stays fixed. The validation-only cutoffs are saved before downloading or inspecting the test predictions. No adapter is selected, retrained or discarded.

## Two different failure modes

A review set comprises four decisions, each scored in both option orders. Split every set into three mutually exclusive outcomes.

1. All eight answers were correct.
2. At least one prediction failed, but each of the four decisions was correct in at least one order. An oracle that knows the gold answers and may select either observed prediction per question could rescue this set.
3. At least one decision was wrong in both orders. Selecting from the two observed answers can never rescue this set.

This oracle is a ceiling on **selection from existing choices**. It has access to the labels. An inference policy never does. The three outcomes are exhaustive. Replacing option tokens, fitting a new classifier or changing the task could exceed the ceiling.

## Comparing inference costs

For each model and seed, take the inclusive 25th percentile of the absolute A minus B score margin on its 128 validation review questions. On each new question, start from one order. If the absolute margin is at or below this frozen threshold, also score the other order. Subtract the reverse margin from the original and keep the original prediction on an exact tie. This cancels a constant preference for one letter. No gold label or schedule metadata enters that decision.

Compare four policies on the same frozen logits, starting independently from either order and averaging the two complete four-question scores. The metric differs from the stricter eight-answer primary outcome.

| Policy | Calls per question |
| --- | --- |
| One pass | 1 |
| Retry uncertain answers | 1 plus the observed retry rate, which can differ from 25% |
| Random retries | Same expected cost within each method and seed |
| Always score both orders | 2 |

For the random comparator, each question independently retries with probability equal to the observed retry fraction for the run. Compute the expected complete-set score analytically by multiplying four conditional probabilities. This cost match is retrospective. Conditional intervals fix those rates. Report differences between selective and random retries with paired 10,000-draw resampling of complete schedules across all three seeds and six styles. Report cases improved and harmed. These are simulated inference call counts from saved outputs. They are not wall-clock savings.

Prior work on [option selection bias](https://arxiv.org/abs/2309.03882) and [multi-variant reliability](https://arxiv.org/abs/2605.02038) motivates this check. We make no priority claim for score averaging or confidence-based retries.

```sh
uv run --no-sync python -m deltakd.retry
# After the normal final audit and calibration report
uv run --no-sync python -m deltakd.retry --final
```
The saved validation cutoffs in `retry.json` have SHA-256 `7db3edce1f6b2b6f03e6d2af388b54e07efd84d5acadb6c8ee747351b760480d` (study run).
