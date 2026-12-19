# DeltaKD · Robustness study

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

This follow-up was designed after inspecting the [pilot](PROTOCOL.md) and the paired-wording results. This document fixes the comparisons before scoring the new held-out file. It is a development record, not an external registration.

## Question

Can a smaller model preserve a dependency across changes in phrasing and answer order after training on a larger model's internal response to an edit?

In a calendar with a meeting, a review and a room, the review can either lead the meeting by a fixed interval or stay at a fixed time. The meeting may move or stay put. A useful model needs both behaviors. Copying the review every time gets three of the four decisions right.

**Why the earlier result needed another test.** We found a shortcut after reviewing the first paired experiment. The rule sentence alone distinguished the two policies by character count. With the requested meeting time and a 74-character threshold, a simple procedure could choose all the supplied alternatives correctly. That establishes an opportunity for a shortcut. It cannot tell us which cues a trained model actually used.

## Fresh cases and input controls

All 176 starting time pairs are distinct and excluded from the previous 380. Each split balances the eight combinations of original-value locations across meeting, review and room. The data seed is 2028. [Generation](deltakd/robust_data.py), [choice reversal](deltakd/robust_inputs.py) and the [shortcut audit](deltakd/shortcut_audit.py) are reproducible without loading a model.

| Split | Schedules | Styles per schedule | Questions |
| --- | ---: | ---: | ---: |
| Training | 96 | 2 of 8 | 2,304 |
| Validation | 16 | 2 new | 384 |
| Held-out schedules | 64 | 6 new | 4,608 |
| Reversed review alternatives | same 64 | same 6 | 1,536 |
| COPA public validation | 100 items | original order | 100 |

Every new validation and test rule pair has the same character count and whitespace word count for a given schedule. Token counts and keyword patterns can still differ. Three test styles place the request before the rule. The controls do not establish that the model can calculate times without options.

| Input | SHA-256 |
| --- | --- |
| Development | `d1275adec2c6c534df8e05f2c8b0b72f16399c5ff77f5f6d861fccf0fe8eeb3b` |
| Development with second-view choices reversed | `65c78eed64c81f9b670f03612cc55aaf44ff22bfad6edcb03de344caade7a088` |
| Held-out including choice reversals and COPA | `6b175cd83d6da7c45534e8c9bafe92c515dbeb148c2b91d38a3a669ebae22aba` |

## Training design

Qwen3-1.7B provides frozen teacher states. Every student starts at the same pinned Qwen3-0.6B revision. Both use the last prompt token at hidden state 21, before any answer. Gold values come from the calendar rules. All methods use the same labels in terms of values. Reversing alternatives changes the A/B label accordingly.

| Method in code | Intervention |
| --- | --- |
| `plain` | Cross-entropy on both wordings with identical option order. |
| `mirror` | Reverse options and labels on the second training wording. Same cross-entropy. |
| `consistency` | Mirror plus consistency between the two distributions after aligning the option order. |
| `bridge` | Consistency plus matching the paired teacher effect defined below. |
| `permuted` | Same loss as Bridge, but reassign each teacher target to another case with the same field, wording pair and original option position. No fixed points. |

For rule $r$, subtract unit-length keep states from unit-length move states within each model to get the edit vector $v_r$. Its relative change across rules is

```math
R = \frac{\|v_{linked} - v_{fixed}\|_2}
{\sqrt{\|v_{linked}\|_2^2 + \|v_{fixed}\|_2^2 + 10^{-8}}}.
```

The numerator captures direction and relative magnitude. The denominator reduces sensitivity to overall movement. This scalar drops information and can be identical for different internal changes. It is neither a calibrated confidence nor a teacher answer.

The teacher target is the mean of its two $R$ values for the same schedule and field. Each student view matches that target using Smooth L1 with unit transition on the difference divided by the larger of 0.1 and the population standard deviation of the 288 teacher targets. The coefficient is 0.1. The consistency term is four times Jensen–Shannon divergence of aligned A/B distributions at temperature 2. The supervised term uses unscaled A/B logits. No teacher or alternate prompt is needed for a single prediction.

Every method uses seeds 17, 42 and 73. Each run makes one pass with 144 steps, two matched sets of eight questions per step, rank-8 query/value LoRA, alpha 16, zero dropout, AdamW at 0.00015, weight decay 0.01 and norm clipping at 1. Use the final checkpoint. The permutation is independent of batch ordering. Compare the same order and initial supervised loss within each seed, allowing the changed targets in Plain.

## Decisions before held-out inference

1. **Primary comparison** is Bridge minus Consistency. For each schedule and wording, require the four review decisions to be correct in both answer orders. Average this eight-of-eight indicator over six styles and then over the 64 schedules and three seeds. Each answer is predicted independently. This is an evaluation stress test. Single-request inference uses one pass per field.
2. Attribute an improvement to matched teacher information only if the primary difference and the Bridge minus Permuted difference both favor Bridge with lower 95% interval bounds above zero. Also require no drop exceeding five percentage points in the linked-move or fixed-move rate relative to Consistency, using the lower bound of each paired difference. No claim of improved safety beyond these decisions is implied.
3. Report the exploratory effects of reversing the second training view (Mirror minus Plain) and distribution agreement (Consistency minus Mirror), all seed results, overall 12-question accuracy and complete schedules, one-order review passes, semantic order flips, required changes and protected values. Keep the original 100 public [SuperGLUE COPA](https://super.gluebenchmark.com/tasks) validation items as a repeated retention diagnostic. COPA has already been used in previous experiments.
4. Resample schedules jointly across all seeds, styles and methods with 10,000 paired bootstrap draws using seed 42. These intervals describe variation across schedules conditional on the models, templates and seeds studied. They do not establish that the effect would repeat over arbitrary seeds or languages. Secondary intervals are exploratory and unadjusted.
5. Freeze all 15 adapters and verify all returned predictions, adapter digests, input hashes, training orders, skipped steps and loss components. Do not use the new test data to tune any setting or pick an epoch. Count the teacher pass separately. Do not collapse speed, accuracy and memory into a single score.

## Precedents and limits

[Contrastive Instruction Tuning](https://aclanthology.org/2024.findings-acl.613/) studies representation alignment across paraphrases. [CROP](https://arxiv.org/abs/2608.13387) uses meaning-preserving and meaning-changing prompt variants to select distillation positions. [Geometry-aware representational alignment](https://arxiv.org/abs/2509.25253) studies hidden feature structure across language models. [Order sensitivity](https://aclanthology.org/2024.findings-naacl.130/) and [worst-prompt performance](https://arxiv.org/abs/2406.10248) motivate the paired checks.

The specific experiment tests a normalized rule-by-action change under two phrasings, a conditional permutation control and separate tests for edits versus preservation. It does not establish a first discovery of consistency training or relational distillation.
