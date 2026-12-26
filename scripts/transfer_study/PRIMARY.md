# DeltaKD-20 · Initial held-out study

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

The first study asked whether a short student learns more from a teacher’s hidden representations than from its answer scores. The teacher made a large difference when few labels were available. A carefully fitted score-only method captured most of that benefit. The [decision plan](LOCK.md) required beating every control, so the main superiority claim failed.

The later [independent check](confirmation/PLAN.md) tests a rule motivated by these results. It uses a fresh evaluation panel and compares the original training pool with an additional, disjoint pool.

## What the student learned

Qwen3-1.7B processed two complementary instructions for each of 4,608 training pairs. DeltaKD-20 used both its scores and three layers of hidden features to fit 2,048 classifier coefficients. The first 20 blocks of Qwen3-0.6B remain frozen. The small readout uses activations at blocks 14 and 20 and the student answers a single prompt. The teacher is absent during inference. A separate set of adapters actually updates weights in the student.

The 12,288-pair panel has 4,096 pairs per source, balanced by class, with distinct text components. It includes 4,096 GLUE QQP validation pairs, 4,096 Redis test pairs and 4,096 PAWS pairs. The PAWS subset includes 162 test, 73 validation and 3,861 unused training examples. The evaluation is a private, custom mix. The procedure excludes known historical text components. It cannot establish what a pretrained transformer has seen.

## Accuracy on the same pairs

Each percentage is the average accuracy of **32 individual fits**. The mean column weights all three label budgets equally. The 16, 64 and 256 columns count training labels **per source**. The 768 development labels, a previously balanced pool and 9,216 teacher prompts per transfer method are additional resources. All transfer methods reuse the same teacher calls.

| Training rule | 16 | 64 | 256 | Mean |
| --- | ---: | ---: | ---: | ---: |
| **DeltaKD-20** | **76.46** | **77.29** | **78.20** | **77.32** |
| Hidden features without the direct score prior | 76.17 | 77.18 | 78.14 | 77.16 |
| Tuned teacher scores | 76.56 | 76.94 | 77.60 | 77.03 |
| Teacher scores with matched regularization | 76.98 | 76.91 | 77.15 | 77.01 |
| Student’s own deeper features and scores, reversed order | 61.18 | 66.70 | 72.62 | 66.83 |
| Labels only, 20 blocks, one order | 60.24 | 66.06 | 72.22 | 66.17 |
| Labels only, 20 blocks, both orders | 58.11 | 63.88 | 71.28 | 64.42 |
| Labels only, 28 blocks, both orders | 58.71 | 64.58 | 71.43 | 64.91 |
| 4B teacher, aligned | 76.54 | 77.19 | 77.68 | 77.14 |
| 4B teacher, scores | 76.61 | 76.92 | 77.42 | 76.98 |

### How much do hidden features add?

Differences below are percentage points, using the unrounded means. The intervals resample examples and training draws together. The decisions also require the corresponding interval with fixed training draws to pass. The original plan uses two-sided 95% intervals for the joint primary question and 98.33% for the practical family.

| DeltaKD-20 compared with | Difference | Crossed interval | Requirement met? |
| --- | ---: | --- | :---: |
| Tuned scores | +0.28 | −0.03 to +0.59 | No |
| Matched scores | +0.30 | −0.10 to +0.70 | No |
| Conditional shuffle, mean of three controls | +0.60 | +0.29 to +0.90 | Yes |
| Labels only | +11.14 | +10.55 to +11.74 | Yes |
| Matched labels only | +11.38 | +10.77 to +11.98 | Yes |
| Reversed student states with the same teacher prior | +7.46 | +6.90 to +8.02 | Yes, a separate diagnostic |

Counting only test-item variation would give +0.02 to +0.54 for tuned scores. Once training draws also vary, the lower endpoint crosses zero. DeltaKD won 24 of 32 budget-averaged draws against tuned scores. At 16 labels the mean difference was −0.10 points, at 64 it was +0.35 and at 256 it was +0.60. These individual budgets are exploratory. A failure to establish superiority does not establish equality.

### Practical results

At 64 labels per source, DeltaKD beat the two-order 20-block and 28-block label-only heads trained with 256 labels by 6.01 and 5.86 points. The adjusted intervals were +5.34 to +6.69 and +5.13 to +6.59. All 32 paired draws favored transfer. With label-blind subset selection within the existing balanced pool, the advantage over the 28-block reference was +5.25 points. In the additional single-order comparison the strongest label-only system reached 72.22% at 256, leaving a 5.07-point gap. The practical result therefore concerns **labels used in each fit**. It does not measure total annotation savings.

With all 4,608 labels, the 25-block order-consistent student reached 78.52% and the 28-block version 78.39%. Their +0.13-point difference had an adjusted interval of −0.29 to +0.55, inside the one-point tolerance. Changing the text order flipped 14.27% of 25-block results, versus 17.20% for single-order training. The fully supervised aligned head scored 78.62% versus 79.13% from teacher scores.

### Is the smaller model better than the teacher?

This depends on what the teacher is allowed to learn. The budget-matched reference was added after the primary results. It recalibrates the same two cached teacher margins on exactly the student's labels. The full calibration uses all 4,608 labels. The teacher and student have different pretraining and inference paths.

| System | Accuracy |
| --- | ---: |
| 0.6B student, full-depth frozen answer with training offset | 61.79% |
| 1.7B teacher, two questions with training offsets | 75.28% |
| Single exported DeltaKD-20, first draw, batched | 76.77% |
| DeltaKD-20, 32-fit mean, 64 per source | 77.29% |
| 1.7B teacher, same labels as each fit | 78.82% |
| 1.7B teacher, all-label calibration | 79.39% |
| 4B teacher, same labels | 81.26% |
| DeBERTa entailment specialist, same labels | 85.41% |

The single exported model fixed 1,670 errors made by the offset-only teacher and introduced 1,486 errors, a net gain of 184. Its net counts were +301 on QQP, +106 on PAWS and −223 on Redis. The 32-fit student trailed the same-label teacher by 1.53 points overall. It led by 1.29 on QQP and 2.04 on PAWS, but both simultaneous intervals included zero. It trailed by 7.91 on Redis. The data do not establish a general win over the teacher.

## Where the result changes

**Source and mechanism.** Averaged across budgets, the advantage over tuned scores was +1.74 on QQP, +0.41 on PAWS and −1.30 on Redis. The exploratory simultaneous intervals over 176 follow-up comparisons were +0.66 to +2.81, −0.43 to +1.25 and −2.28 to −0.31. This analysis motivated the separate confirmation. The same-prompt swap from both student signals to both 1.7B signals raised mean accuracy from 66.36% to 77.32%. Replacing features alone gave 76.98%, replacing only the score prior gave 69.55%. A score-only head that uses score geometry is a stronger control than replacing just the prior.

**Geometry.** The projected feature controls preserved the training signal's spectrum. The real map led by 11.23 points against unrestricted rotations and 0.63 points against rotations that also kept selected score and length associations. Those smaller residual differences support studying how features pair with examples. They do not identify a causal mechanism or prove general superiority over tuned scores. See the [rotation control](SPECTRUM.md).

**New sources.** With 64 labels per original source, the equally weighted balanced accuracy on 5,518 external pairs was 65.31% versus 64.62% for tuned scores. The exported first draw reached only 61.88%. MQP, STS-H, PIT and Opusparcus are distinct tasks. Paired rewrites and topic clusters are kept together when estimating external uncertainty. The sample is unsuitable for clinical or automated answer-reuse claims.

**Adapter fine-tuning.** The four training arms and five paired seeds produced 40 checked checkpoints, with 409,600 trainable parameters per fit. Raw answer accuracy was 74.99% for features, 74.16% for scores, 74.73% for shuffled features and 74.04% for labels. The adjusted feature-minus-score interval was −0.15 to +1.68. With a shared 25-block probe, both feature and score adapters reached 79.36%. This result depends on the readout.

**Multiple choice.** On 4,009 filtered questions from QASC, CommonsenseQA and Social IQa the 20-block aligned extension gained 9.61 points over labels alone but lost 2.01 against matched score transfer (95% interval −2.64 to −1.39). It lost in every one of 32 paired draws. The full-depth frozen student's training-only answer-position correction raised its average from 32.97% to 45.82%. Calibration is established prior work. These questions form a separate experiment. Earlier science-only and paraphrase panels have different samples and baselines.

## Runtime and repeatability

The 20-block body has 470,201,344 parameters. The 66,314-byte export holds a readout with four folded normalization options. In a controlled depth test on one Colab T4, single-pair mean time was 29.93 ms at 20 blocks, 37.18 at 25 and 42.08 at 28. The 20-block speed ratio was 1.41× against 28 blocks. The second timing study paired the student and each reference on the same development inputs in randomized order. Two-prompt or two-direction references process both views in one batch.

| Reference | One pair, student / reference | Speed ratio with 95% interval | Batch of 32, student / reference | Speed ratio with 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 1.7B teacher | 30.65 / 42.59 ms | 1.39× (1.34–1.44) | 163.32 / 973.92 ms | 5.96× (5.90–6.03) |
| 4B teacher | 29.70 / 82.47 ms | 2.78× (2.48–3.09) | 164.17 / 2,206.33 ms | 13.44× (13.12–13.75) |
| NLI specialist | 30.25 / 22.60 ms | 0.75× (0.72–0.77) | 165.32 / 248.98 ms | 1.51× (1.41–1.59) |

Each timing has 144 warm calls. Ratios divide mean reference time by mean student time. Hardware loading, tokenization, downloads and model loading are outside the measured forward pass. The small specialist is faster on individual requests. Nothing here measures the earlier contract-routing optimization.

The packaged students reproduced every recorded batch decision on the 17,806 pairs. Running DeltaKD-20 one at a time changed 160 decisions. Main-set accuracy moved from 76.77% to 76.87%. Numerical variation around zero is relevant in deployment.

The [audit](study_audit.py) checked 43,090,520 primary binary predictions, 26,620 per-fit metric rows, all 94 comparisons and the checkpoint selections. A [second implementation](RECHECK.md) recovered all ten planned estimates and decisions using a fresh 20,000 resamples. Its largest interval endpoint change was under 0.015 percentage points. The choice branch was checked separately.

[Learning method](METHOD.md) · [Research and source links](RESEARCH.md) · [Full rebuild](RUN.md) · [Teacher controls](figures/CONTEXT.md) · [Comparison plan](LOCK.md)
