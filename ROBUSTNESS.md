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

## Additional external diagnostic

We fixed this check during development, before scoring the 15 frozen adapters or the unadapted student on the external file. It is separate from the primary test. The [Balanced COPA dataset card](https://huggingface.co/datasets/pkavumba/balanced-copa/blob/main/README.md) describes the public training split and its [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. [Work on causal reasoning controls](https://aclanthology.org/2021.acl-short.20/) motivates checking whether a model changes its answer when the premise changes.

- Use the published file pinned in [the converter](deltakd/balanced.py). Keep attribution with the downloaded material. The project does not train on the file. The underlying models may have encountered it in pretraining.
- Exclude the 100 pairs overlapping the previous COPA diagnostic and one contradictory pair with identical premises. Trim whitespace and align options using answer text. Require both members of each of 399 pairs to be correct. Also report item accuracy over 798 questions.
- Compare each method with the unadapted student and compare Bridge with Consistency. Bootstrap entire pairs across fixed seeds. This analysis measures retention on a different task. It is an adapted subset of public data and supplies no official test or leaderboard score.
- The adapted input has SHA-256 `052c740172cc2a611d4f150d4eb733c191275ce7a7118cced0a4153aa8c40df7`.

## Exploratory position correction

This analysis was added after the first validation runs and fixed before held-out scoring. It leaves the primary comparison unchanged. For each checkpoint, fit a single offset to the A-minus-B logit difference on the 128 validation review choices. Minimize mean binary cross-entropy plus 0.005 times the squared offset. Freeze these offsets, the validation data digests and the adapter digests. Apply the correction without a second model call. Compare with the original scores and a separate two-pass diagnostic that subtracts the reversed-order margin from the original margin. The diagnostic costs two calls per question and uses the original order for ties.

## Reproduction

Use the environment setup in the [runbook](RUNBOOK.md). The COPA preparation command below is needed only if the verified file is absent. A clean reproduction needs a fresh output directory and a single available Colab GPU. The new training and held-out rows are separate files. The local driver sends just the requested file and the experiment code. Repeated names are refused. Stop on any error and check the transfer receipt before retrying.

```sh
uv sync --frozen --extra report
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync python -m deltakd.copa --output artifacts/data/copa.jsonl
uv run --no-sync python -m deltakd.robust_data
uv run --no-sync python -m deltakd.robust_inputs
uv run --no-sync python -m deltakd.shortcut_audit
uv run --no-sync python -m deltakd.balanced
colab new -s deltakd-robust --gpu T4
uv run --no-sync python scripts/colab.py --session deltakd-robust --robust --timeout 3200 --name teacher --data artifacts/robust/data/mirrored.jsonl -- --method teacher --eval-batch 40
uv run --no-sync python scripts/colab.py --session deltakd-robust --robust --timeout 3200 --name fit42 --data artifacts/robust/data/mirrored.jsonl -- --train-suite mirror consistency bridge permuted --seed 42 --quartets 4 --eval-batch 48
uv run --no-sync python scripts/colab.py --session deltakd-robust --robust --timeout 3200 --name plain --data artifacts/robust/data/development.jsonl -- --train-suite plain --seeds 17 42 73 --quartets 4 --eval-batch 48
uv run --no-sync python scripts/colab.py --session deltakd-robust --robust --timeout 3200 --name fit17 --data artifacts/robust/data/mirrored.jsonl -- --train-suite mirror consistency bridge permuted --seed 17 --quartets 4 --eval-batch 48
uv run --no-sync python scripts/colab.py --session deltakd-robust --robust --timeout 3200 --name fit73 --data artifacts/robust/data/mirrored.jsonl -- --train-suite mirror consistency bridge permuted --seed 73 --quartets 4 --eval-batch 48
uv run --no-sync python -m deltakd.robust_audit
uv run --no-sync python -m deltakd.calibration
uv run --no-sync python scripts/colab.py --session deltakd-robust --robust --timeout 3200 --name final --data artifacts/robust/data/heldout.jsonl -- --evaluate plain/plain_17 fit17/mirror fit17/consistency fit17/bridge fit17/permuted plain/plain_42 fit42/mirror fit42/consistency fit42/bridge fit42/permuted plain/plain_73 fit73/mirror fit73/consistency fit73/bridge fit73/permuted --eval-batch 48
uv run --no-sync python -m deltakd.robust_audit --final
uv run --no-sync python -m deltakd.robust_report
uv run --no-sync python -m deltakd.calibration --final
uv run --no-sync python -m deltakd.curves --input artifacts/robust/results --output artifacts/robust/report
uv run --no-sync python scripts/colab.py --session deltakd-robust --transfer --timeout 3200 --name base --data artifacts/transfer/data/balanced.jsonl -- --method base --eval-batch 48
uv run --no-sync python scripts/colab.py --session deltakd-robust --transfer --timeout 3200 --name transfer --data artifacts/transfer/data/balanced.jsonl -- --evaluate plain/plain_17 fit17/mirror fit17/consistency fit17/bridge fit17/permuted plain/plain_42 fit42/mirror fit42/consistency fit42/bridge fit42/permuted plain/plain_73 fit73/mirror fit73/consistency fit73/bridge fit73/permuted --eval-batch 48
uv run --no-sync python -m deltakd.transfer_report
colab stop -s deltakd-robust
```

The primary audit checks file hashes, per-question scores, the exact optimizer sequence, teacher scaling and counterbalanced permutations. On completion, the two study trees under `artifacts/` each have a report, per-case tables and prediction files. The raw training steps, sampled resource use, checkpoints and source data stay local.
