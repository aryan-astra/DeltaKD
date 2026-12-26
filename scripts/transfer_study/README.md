# DeltaKD-20

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

**The clearest result was fewer false duplicate matches.** Among 1,000 pairs of questions labeled as different, the feature-trained student made about 36 fewer false matches than a student trained using teacher scores alone. This is the estimate on the fresh QQP sample with fresh training data. The same pattern held at all three training sizes on both evaluation panels. It came from a follow-up error analysis.

The two broader predictions we recorded internally for the fresh test both failed. The feature method did not lose on Redis as expected. A new rule that varied how much to trust the teacher's scores did not beat a simple fixed blend. Those results rule out presenting the rule as a general improvement.

[Open the aggregate Colab notebook](../../docs/transfer/Results-DeltaKD.ipynb) · [How it learns](METHOD.md) · [First experiment](PRIMARY.md) · [Research and data](RESEARCH.md) · [Confirmation plan](confirmation/PLAN.md) · [Run and verify](confirmation/RUN.md)

## Which model is ours?

The research model is **DeltaKD-20** (`aligned`). It classifies two English texts as having the same or different meaning. Qwen3-1.7B supplies two answer scores and three layers of internal features for each training pair. We learn which features of Qwen3-0.6B predict those teacher features, then fit a small classifier with the available labels. The deployed student runs just the first 20 of its 28 blocks and uses one prompt. It needs no live teacher or stored training examples.

The trained part is the readout. We keep the backbone frozen. This is a model for pair classification, with a separate multiple-choice study. We did not transfer the teacher’s entire weight matrices or demonstrate an improvement in general conversation. The [adapter experiment](PRIMARY.md#where-the-result-changes) separately updated student weights.

`score` uses the same teacher responses, student features, text pairs and selected answers, with its own settings tuned during development. `score_matched` uses score information with the aligned method's settings. `teacher_calibrated` uses the actual 1.7B teacher at evaluation, with logistic calibration on the same selected labels. `gold` learns from labels alone. A self-distilled model belongs to the controls and earlier studies.

## What changed on new examples?

The [initial experiment](PRIMARY.md) used 12,288 held-out pairs. Its mean advantage over tuned scores was +0.28 percentage points, with a crossed 95% interval from −0.03 to +0.59. That result did not establish overall superiority. It gave us a specific idea to check on unused examples. We recorded the [plan](confirmation/PLAN.md) before the second selection and froze the weights and predictions before opening the answer key.

We then evaluated **34,816 previously unused pairs** from public training tables. One pool reused the original 4,608 training examples. A second pool used 4,608 disjoint examples and new label draws. The pools share a single fresh evaluation panel. The second pool is the stricter check. Each of QQP, PAWS and Redis contributes one third to the reported accuracy despite their different sizes. Each class receives half of its source’s weight.

### Fresh training pool on the new panel

Each number averages 32 individual fits. Columns show the total number of labels supplied to each fit, split equally across the three sources. The mean gives equal weight to the three label counts. None of these numbers is a vote of 32 models.

| Method | 48 labels | 192 labels | 768 labels | Mean |
| --- | ---: | ---: | ---: | ---: |
| **DeltaKD-20** | **78.73%** | **80.08%** | **81.53%** | **80.11%** |
| Tuned teacher scores | 78.10% | 79.05% | 80.19% | 79.11% |
| Matched teacher scores | 77.66% | 78.21% | 78.95% | 78.27% |
| Hidden features without score prior | 78.44% | 80.00% | 81.49% | 79.98% |
| Labels only | 62.57% | 69.89% | 76.95% | 69.80% |
| Teacher with the same labels | 77.59% | 80.16% | 80.77% | 79.51% |
| Adaptive blend | 78.92% | 79.94% | 81.29% | 80.05% |
| Fixed one-third score blend | 78.94% | 80.13% | 81.49% | 80.19% |
| Fixed half score blend | 78.88% | 80.00% | 81.33% | 80.07% |

![Label-only and transfer accuracy at each label count](../../docs/transfer/label-efficiency.png)

**Label efficiency.** DeltaKD-20 at 192 labels exceeded the strongest earlier label-only configuration at 768 by 3.14 points on the fresh pool and 3.35 on the original pool. Both held for all 32 paired draws. The comparisons use unrounded scores. Each transfer method also used 9,216 teacher prompts for the training pool. Development involved 768 labels, and balanced sampling itself used known class membership. The result concerns labels used per fit. It does not establish a fourfold reduction in total labeling cost.

**Teacher comparison.** The 192-label student mean was just below the larger teacher’s 80.16%. With 768 labels the point estimate was higher. Across budgets, differences varied with the data source. The overall advantage over the teacher was uncertain. In the first study, the label-matched teacher was ahead at 192 labels.

| Fresh pool, averaged across label counts | Test pairs | DeltaKD-20 | Tuned scores | Teacher with equal labels | Difference from teacher, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| QQP questions | 16,384 | 80.58% | 78.48% | 77.64% | +2.94 |
| PAWS sentences | 2,048 | 72.35% | 71.72% | 71.46% | +0.89 |
| Redis paraphrases | 16,384 | 87.41% | 87.13% | 89.43% | −2.01 |
| Equal mean | 34,816 | 80.11% | 79.11% | 79.51% | +0.61 |

Pooling all items directly produces a different student number, 83.31%, because PAWS is smaller and harder. We use the planned equal-source score throughout.

![Comparison with a teacher using exactly the selected student labels. Intervals here use the earlier 714-contrast analysis.](../../docs/transfer/student-teacher.png)

### What the adaptive rule tested

We measured how often the teacher answered each source's labeled training questions correctly. A smoothed estimate of which source ranked highest determined how strongly to use score transfer. The rest went to hidden-feature alignment. The combined result still fits in a single readout. The rule added no teacher calls and no second student pass.

1. **Source hypothesis failed.** Alignment was expected to beat both score controls on QQP and lose against both on Redis. The QQP part held. On Redis the difference versus tuned scores was +1.38 with original training and +0.28 with fresh training. The earlier test had shown −1.30. The sign did not generalize.
2. **Adaptive hypothesis failed.** The adaptive mean was 79.57% and 80.05% for the original and fresh pools. It trailed the one-third blend by 0.32 and 0.13 points respectively. On the fresh pool with 192 labels, the rule assigned Redis a mean score weight of 97.2%. A teacher's high accuracy on a source did not imply that the smaller model should rely on score transfer there.

Both decisions required every specified comparison in both pools with both forms of 97.5% uncertainty intervals. An independent numerical check reproduced all 20 estimates and decisions. The highest observed mean cannot be used to switch the research model after grading.

![The adaptive rule failed to improve on the fixed blends](../../docs/transfer/adaptive-test.png)

## Where the student improved

The student learned to reject more nonduplicate QQP questions. For the new training pool the false-positive rate fell from 24.29% to 20.71% compared with score transfer. That is **3.58 percentage points** or **14.75% fewer false matches relative to that baseline**. The distinction matters. This is neither a 14.75-point accuracy gain nor an estimate for arbitrary user traffic.

| Training and QQP data | Score-only false positives | Aligned false positives | More nonmatches correctly rejected, points | Change in true matches found, points |
| --- | ---: | ---: | ---: | ---: |
| Original training, first test | 24.00% | 20.83% | +3.18 [1.62, 4.73] | +0.30 [−1.50, 2.10] |
| Original training, fresh test | 23.40% | 20.19% | +3.21 [2.26, 4.15] | −0.18 [−1.31, 0.96] |
| Fresh training, fresh test | 24.29% | 20.71% | +3.58 [2.62, 4.55] | +0.62 [−0.48, 1.71] |

![Changes in recognition of different questions and true duplicates](../../docs/transfer/false-matches.png)

All nine combinations of training size and evaluation setting favored the feature method for correct rejections. In the fresh pool the improvement was 3.61, 3.62 and 3.52 points at 48, 192 and 768 labels. The true-match intervals still permit a small loss or a gain. We cannot claim that recall is preserved. The mean QQP ranking measure, ROC AUC, also rose from 86.22% to 88.54% in the fresh pool. That observation is descriptive. We did not adjust a threshold on test data.

### Check the QQP numbers

Open [Verify-QQP.ipynb](../../docs/transfer/Verify-QQP.ipynb) in Colab and choose **Run all** on CPU. It includes the [aggregate QQP counts](../../docs/transfer/qqp-counts.csv). The default compares the aligned student with the separately tuned score student. You can change the training pool, test panel, label count and draw. No model download or raw questions are required.

For example, the **single exported model** trained with 192 labels on the fresh pool corrected 468 false matches made by score transfer and introduced 210 new false matches among 8,192 nonduplicates. Among 8,192 real duplicate pairs, it fixed 381 missed matches and introduced 332 new misses. Overall it answered 307 more pairs correctly than the score student on this QQP sample. This is one specific fit. The 14.75% reduction above is calculated across the full set of draws and budgets.

The count file comes from the restored margins. The independent recount uses sorted score comparisons for AUC and checks true and false decisions separately. All 1,728 comparisons of individual method results agreed with the earlier tables. The counts reproduce the point estimates. Resampling intervals require the underlying paired items and are recorded separately.

### How strong is the evidence?

The bracketed intervals in both tables use an exploratory, enlarged set of simultaneous intervals. The [diagnostic protocol](lab/CLASSES.md) uses 20,000 paired resamples, covering 384 class comparisons plus the [original 714 follow-up contrasts](lab/BANDS.md), including duplicates. It combines a maximum standardized-deviation rule within each resampling group and an allowance for ten groups. The resulting approximate joint coverage target is 95% for that defined family. We report the crossed version that varies test examples and the matched training draws. We also computed item-only bands. The student–teacher graph identifies the earlier, narrower 714-comparison analysis explicitly. The broad checks were added **after** inspecting results. They cannot correct for everything tried across this project.

| DeltaKD-20 minus reference, percentage points | Original pool on fresh test | Fresh pool on fresh test |
| --- | ---: | ---: |
| Tuned scores, all sources and budgets | +1.00 [0.21, 1.80] | +1.00 [0.31, 1.69] |
| Matched scores | +2.09 [1.04, 3.14] | +1.84 [0.89, 2.80] |
| Fixed one-third score blend | −0.003 [−0.30, 0.30] | −0.07 [−0.34, 0.19] |
| Same-label teacher | +0.57 [−1.49, 2.63] | +0.61 [−1.36, 2.58] |
| Same-label teacher on QQP | +2.32 [0.51, 4.12] | +2.94 [1.10, 4.78] |
| Same-label teacher on Redis | −2.36 [−4.65, −0.07] | −2.01 [−3.91, −0.12] |
| Labels only, student uses 192 and reference uses 768 | +3.35 [1.86, 4.85] | +3.14 [1.73, 4.55] |

The data suggest that hidden representations help distinguish nonduplicates on this task. They do not establish that hidden signals always help, that all other score-transfer techniques would lose, or that this is a new best result on a public benchmark.

## Deployment and resource use

The release includes the **first** 192-label fit of each pool. The fresh aligned export obtained **79.08%** with source-specific normalization, versus **77.74%** for score transfer and **79.26%** for the calibrated teacher. Its own training procedure averaged **80.08%** at that label count. The mean and the single model answer different questions. With a pooled fallback in place of source-specific normalization, the same export scored **76.02%**, below the score-only fallback at **77.55%**. This switches only the normalization while holding the prompt fixed. It does not test transfer to a new dataset.

On the Colab T4, student feature capture on the 34,816 new pairs took 175.4 seconds, and collecting the two teacher responses per pair took 1,026.5 seconds. They used different batching and collection paths. For a controlled speed comparison, use the [paired timing study](PRIMARY.md#runtime-and-repeatability), where the student took 30.65 ms per pair versus 42.59 ms for the teacher and 163.32 ms versus 973.92 ms for a batch of 32. The architecture is the same, but these earlier timings are separate from the fresh accuracy study. They do not measure the contract-extraction optimization.

The fresh training pool took 23.3 and 23.9 seconds for student features in the two orders and 147.3 seconds for teacher capture. Peak allocated memory recorded during the teacher training-input capture was 3,687.5 MiB. The GPU fit stage for this pool took 9.8 seconds from cached inputs. GPU setup, model downloads, validation, grading and verification are additional work. The independent CPU notebook reconstructed the three 192-label readouts to within 8.52 × 10⁻¹² in coefficient values.

## Integrity and limits

- We audited all 39,424 new training and test pairs. The component and exact normalized-text checks found no reuse in the selected data. We also checked 30 test pairs flagged for similar wording. Omitting them changed every planned difference by less than 0.006 points.
- We checked 100,270,080 stored binary decisions from 15 methods across both pools, three budgets and 32 draws. This count includes controls and repeated references. It represents **34,816 distinct test pairs**. The independent resampling program recovered all 20 planned decisions and all point estimates, with a largest endpoint difference below 0.013 points.
- QQP, PAWS and Redis are public data. Redis is synthetic. The confirmation uses the first of the three Redis training shards. The custom test is drawn from unused public training records. We cannot exclude pretraining exposure. These results belong to the stated draws, split choices, tasks, model family and supervision budgets. The [TinkerBench protocol](https://thinkingmachines.ai/news/tinkerbench/) evaluates a different unit of work. We have no official TinkerBench score.
- The repository contains the aggregate results notebook and selected charts. The study’s raw examples, learned weights and private evidence stay outside Git. The [running guide](confirmation/RUN.md) separates lightweight checks, live inference and restoration of the private evidence. Earlier pilots, the adapter study and separate multiple-choice results remain in their own analyses.
