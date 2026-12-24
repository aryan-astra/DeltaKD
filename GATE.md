# Bounded correction on previously graded contracts

This is a post hoc efficiency experiment. We have seen the first round of test F1. We reuse the same weights, scaling and cutoffs without fitting again. We preselect a single correction cap of two development standard deviations in either direction. We will report changes to the original predictions and F1. No search over clipping or gate thresholds.

If the retriever term is more than twice the correction weight away from the acceptance cutoff, even the largest allowed correction cannot affect the result. Omit the small model there. Test exact agreement to the clipped rule on identical activations. Separately measure any differences from actual GPU rebatching. Check both teacher residual and label-only ranking, which share the same gate. Compare a confidence-based skip to zero correction and a random set of the same size as secondary analyses.

Time a warm Qwen3-0.6B twice per mode on the same T4 in full, gated, gated, full order after a 96-candidate warmup. Include prompt formatting, tokenization, GPU inference, copying the final hidden features, and computing the small linear scores. Report model-stage times. Exclude loading, initial retrieval, generating the active mask, scoring and file I/O. Publish candidate counts, elapsed times, peak GPU allocation, raw results and seed 42 random-selection check. Half-precision arithmetic may change close calls under a new batch layout. This is a systems test on known inputs, with no inference about new task accuracy.

## Follow-up on batching

The original variable-size experiment selected 404 of 4,885 inputs. Model-stage time averaged 58.79 s in full and 5.33 s selectively. Despite exact agreement when reusing activations, two candidate decisions changed under real rebatching. This led to a second, explicitly post hoc [experiment](scripts/contract_demo.py).

For lexical margin z and neural margin h, both standardized using the saved development statistics, accept a candidate when

```text
0.9 z + 0.1 clip(h, -2, 2) >= 0.4
```

The largest correction is 0.2 in magnitude. A candidate strictly outside the interval from 0.2 to 0.6 for the first term alone cannot cross the cutoff. Keep both endpoints and a small numerical tolerance in the active set. The cap is a modeling choice.

Group prompts by lengths rounded up to a multiple of 32 tokens. Keep the row count fixed per group, fill the last batch with repeated copies of its last real row and discard padding rows from the output. The timed order was correction off, selective, full, full, selective after warmup. The clock now includes candidate retrieval and final answer construction. All four neural runs produced identical answer files. [Measured outcomes](FINDINGS.md)
