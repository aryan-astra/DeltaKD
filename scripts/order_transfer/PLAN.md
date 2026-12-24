# DeltaKD order transfer experiment

This is a decision record for a Colab experiment. The original calendar and contract results motivated a separate test on four-choice science questions. This study does not score a TinkerBench agent.

## Data boundary

Use the pinned ARC Easy and Challenge training sets. Allow development on their validation sets. Reserve the two ARC test splits for confirmation and the OpenBookQA and SciQ test splits for transfer. Exclude non-four-way items, empty or duplicate answers and repeated normalized question stems across all splits, first occurrence wins. The resulting counts are 3,347 fitting questions, 858 development questions and 4,993 test questions. Shuffle each question using a deterministic stem-derived order, then rotate through all four positions. The rotations test positional sensitivity. They do not cover all 24 orders. Moving answer choices can invalidate rare position-dependent questions. Repeat the analysis with such wording flagged. Public pretraining overlap is unknown.

## What changes

Qwen3-1.7B and Qwen3-0.6B stay frozen. At the final prompt token, read the scaled attention scores after rotary embeddings at each choice letter and its first and last content tokens. Subtract the question mean and a position bias measured on the training data. Align choice scores by answer identity. Each prediction uses only one presented order. The fitted head has 1,344 shared attention coefficients plus one letter-score coefficient, with fixed training statistics. No backbone weights are fine-tuned.

For each training question, a projection fitted on the opposite training fold predicts the teacher's average letter evidence in the other three orders from the teacher's attention. Average those estimates, then scale the target by 0.25 plus the fraction of variation between answers relative to variation between answers and rotations. Regress the student's mean score toward the target while penalizing score changes across rotations and large weights. This is an attempt to transfer the part of the teacher's answer preferences that survives order changes.

Controls use the same student features and training grid. Compare labels alone, the student's own signals, reassigned targets, teacher scores directly, and removing confidence weighting. Record the unmodified model, a letter bias correction and averaging four student calls. Search five regularization settings, maximizing the sum of validation accuracy and the all-four success rate for each method. Use fixed settings separately to check transfer without validation selection. Label-budget curves use five fixed training subsets at each size. The controls that require no training labels still use the public prompt corpus. Development labels inform model design.

## Decisions

Use all four rotations to estimate how well a **single** answer will do under random presentation. Average correctness within a question, then across questions. Also require the correct answer under all four rotations as a stricter reliability measure. Report the fraction with an identical answer, including consistently wrong ones, separately. Four-call voting is evaluated once per question by mean aligned scores.

Resample whole questions, keeping the four predictions and all methods paired, 10,000 times (seed 4217). Report test results by dataset and pooled. The training corpus, fitted heads, two model revisions and prompt format are fixed. Intervals describe variation across questions only. Confidence intervals for exploratory comparisons are unadjusted. No leaderboard, time savings, model-wide or first-of-kind claim follows from these scores.

## Confirmatory comparisons

Development results favored the aligned fit on all-four correctness by a small amount. The held-out primary method is aligned. Use pooled ARC test as the primary population. Report the two independent dataset results even if they disagree. Estimate differences from the training-set bias correction, label-only training, matched self-distillation and direct multi-order teacher scores with the same grid. Call teacher feature alignment superior only if both average correctness and all-four correctness have positive paired 95% lower bounds against all four controls. Treat the rule as an intersection, requiring every component to pass.

A second, practical question is whether omitting training answer labels costs less than one extra error per 100 randomly ordered questions compared with 3,347 labeled examples. Require the paired 95% lower bound above -0.01 against the label-only head. Also check the impact on all-four success against a two-point margin. These thresholds are internal engineering targets selected after inspecting validation, before any test predictions. A similar result with self-distillation would weaken attribution to the larger teacher. For secondary diagnostics, report accuracy in just the initial random order and a four-pass student ensemble. Compare the same regularization settings (4, 0.15) without grid selection as a sensitivity check.

Related work includes [teacher-student permutation debiasing](https://aclanthology.org/2024.findings-acl.81/) and [query-key scoring](https://arxiv.org/abs/2410.02343). These methods precede this study. Our experiment uses post-rotation keys at three option positions with a learned cross-model projection. It does not reproduce the prior study's pre-rotation end-of-line head selection.
