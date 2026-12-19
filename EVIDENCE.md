# DeltaKD · Evidence behind the controls

The [robustness study](ROBUSTNESS.md) tests one narrow claim. Given the same gold answers and student consistency training, does the **correct assignment** of an internal teacher response help? The [supplementary checks](PROBES.md) investigate where this response and the resulting decisions break down.

## The nearest research

| Evidence | What carries over | What we still need to show |
| --- | --- | --- |
| [Causal Distillation for Language Models](https://aclanthology.org/2022.naacl-main.318/) · 2022 | Intervention-based distillation has precedent. | Our calendar edits change text. We cannot infer a causal circuit inside the model. |
| [Contrastive Instruction Tuning](https://aclanthology.org/2024.findings-acl.613/) · 2024 | Different wordings can supervise consistency. | A useful feature must improve on a student already encouraged to agree across wordings. |
| [General Permutation Debiasing](https://aclanthology.org/2024.findings-acl.81/) · 2024 | A model can learn from a teacher's permutation ensemble. | Our signal measures internal change under two rules. It needs both a shuffled control and a comparison to output debiasing. |
| [Geometry-aware alignment](https://arxiv.org/abs/2509.25253) · 2025 | Relational hidden-state alignment already exists. | Does compressing two edit vectors into one scalar discard the direction needed to follow a rule? |
| [CROP](https://arxiv.org/abs/2608.13387) · 2026 preprint | Meaning-preserving and meaning-changing edits can inform distillation. | We match a rule-by-action interaction at the end of a prompt. CROP uses changes to guide selection of supervision positions. |
| [Robust distillation](https://proceedings.mlr.press/v216/wang23e.html) · 2023 and [small-model seed instability](https://aclanthology.org/2026.findings-emnlp.2063/) · 2026 | Average scores can hide failures on a group or training run. | Report each seed. A schedule bootstrap conditions on these three seeds and cannot establish stability over training runs. |

We found no evidence that the individual ingredients are new. The contribution under examination is a controlled test of a **rule-specific teacher signal** against two explanations for apparent improvement. The first is consistency across presentations. The second is regularization from any approximately matched teacher target. A literature search cannot establish priority.

## Why check direction?

For every question, let *m* be the score of the alternative value minus the score of the original value, regardless of which letter contains it. Let *M* be the linked-minus-fixed difference in *m* when the meeting moves, and *K* the same difference when it stays. The signed interaction is *M − K*. For the review, a positive interaction has the intended direction. Inspect *M* and *K* separately. An unwanted response on keep requests can produce a misleading interaction. The meeting and room are controls because the rule should not affect them. This follows the logic of [factorial language model tests](https://aclanthology.org/2020.acl-main.158/).

The hidden signal *R* in Bridge is unchanged if the two rules exchange roles. It can measure that an internal change occurred without specifying which value should win. [The training-only diagnostic](deltakd/interaction.py) compares both answer orders for the same wording. It includes a strict ranking check. With a common threshold on the change margin, the one review that must move can be separated from the other three only if it scores higher than every one of them. A perfect threshold for a single quartet can be impossible to use elsewhere.

The [matched permutation](deltakd/experiment.py) preserves the field, pair of wordings and original answer position. Each stratum contains three targets. A derangement is a three-cycle. For centered targets in a stratum its dot product with the original targets is minus half their squared norm. The control deliberately breaks the residual pairing while retaining differences among strata. It is an active mismatch control. This makes a separate teacher-free baseline essential.

## Why check the answer format?

[Order sensitivity](https://aclanthology.org/2024.findings-naacl.130/), [selection bias](https://arxiv.org/abs/2309.03882) and [differences between scored and generated answers](https://aclanthology.org/2024.findings-acl.441/) all limit interpretation of multiple-choice scores.

- [The one-pass correction](deltakd/calibration.py) adds a validation-fitted intercept to the A minus B score. On a balanced validation set this is regularized prior matching. The two-call correction subtracts the reversed margin. For binary choices its decision agrees with averaging aligned probabilities, up to exact ties.
- [The retry analysis](RETRY.md) asks how often a second pass could recover a decision and whether confidence helps allocate calls. Every test score comes from frozen predictions.
- [The format probe](scripts/option_probe.py) crosses the label of the original time with which line appears first. It also tries a label and assistant-prefix change inspired by [Tinker's decision recipe](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/decisions/) and [output prefilling](https://arxiv.org/abs/2505.15323). The comparison changes two formatting elements together. The final A/B instruction stays fixed. We measure the unrestricted probability mass assigned to the two letters separately from accuracy conditional on one of them being selected.
- [TinkerBench](https://thinkingmachines.ai/news/tinkerbench/) evaluates agents carrying out training tasks across a performance and cost frontier. Running DeltaKD in Colab does not produce a TinkerBench score. [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) addresses student-generated contexts. This forced one-token task has no preceding student-generated answer tokens.

## Practitioner leads

A [Hugging Face discussion](https://discuss.huggingface.co/t/llama-modes-load-one-gguf-once-then-chat-boolean-choice-and-scale/180762) and a [Reddit evaluation thread](https://www.reddit.com/r/MachineLearning/comments/1d449tv) suggested checking alternative labels. A [small-model tuning account](https://www.reddit.com/r/LocalLLaMA/comments/1v4hogf/i_distilled_an_8b_teacher_into_a_06b_student_on/) and its [code](https://github.com/sciences44/distill-your-docs) suggested checking for losses outside the target task. These accounts motivate controls. They supply no evidence for DeltaKD's performance.

## A falsifiable next training comparison

If matched features fail, first test whether a smaller model can improve without a teacher by increasing the weight of its hardest decision in each complete group. One fixed candidate mixes equal parts mean cross-entropy and the log of the mean exponentiated per-question loss, computed stably within each group of eight. [Tilted empirical risk](https://arxiv.org/abs/2007.01162) and [permutation robustness](https://arxiv.org/abs/2502.14628) are relevant precedents. The mixture is a proposal. It was not one of the five trained methods.

Keep groups, label supervision, data order, optimizer and evaluation questions fixed across a mean-loss control, the tilted student, the tilted student with matched features and the tilted student with mismatched features. Hold out fresh phrasings and fresh schedules. Compare the teacher against the student on exactly the same inputs. An improvement due to reweighting alone would favor a cheaper approach and would leave the feature-alignment hypothesis unsupported.
