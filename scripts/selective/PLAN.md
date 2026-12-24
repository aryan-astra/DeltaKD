# Selective alignment protocol

## Question

Can a smaller instruction-tuned model learn when a change in wording should reverse its answer? The proposed method uses the larger model's guidance only for training pairs where both teacher answers are correct and at least one frozen student answer is wrong. This is a follow-up to the multiple-choice work. No official TinkerBench agent run is claimed.

## Design fixed before held-out scoring

Use 512 training pairs, equal parts SST-2 and QQP. Each input appears twice with opposite requests. Source rows are sampled with a fixed seed, balanced by label, excluding short or repeated normalized texts and prompts longer than 160 tokens. The 128 development pairs are disjoint. They informed the pilot. The primary test has 512 SST-2 and 512 QQP validation pairs with new wording. Report transfer separately on 384 PAWS, 384 binary TweetEval sentiment and 240 MRPC pairs. These are custom, filtered paired-instruction tasks. Follow the public binary labels and their complements. They can be noisy on ambiguous examples. The five datasets are not full official leaderboard runs.

Held-out base model activations were cached before this protocol was recorded. No held-out score was calculated or used for selection. Only training and development statistics and pilot runs on development data were inspected. Use three fixed seeds (17, 42, 73), 64 updates per model, 16 pairs per update and the same sampled order within seed. Keep both pilot results. Repeat all arms from initialization. No early stopping. The LoRA rank is 8 on Q and V in the final four blocks. Reuse identical frozen prefixes and check that the full model agrees. All model training, scoring and timing use a Colab T4.

## Methods

Labels is standard supervised Yes/No cross-entropy. Self-only uses the student's frozen paired scores and features without training labels. Self uses 75% label and 25% student probability loss, plus student feature preservation. Outputs substitutes paired teacher probabilities throughout without geometry. Dense adds teacher feature alignment throughout. Hybrid substitutes teacher scores and teacher geometry only on eligible pairs, otherwise using self. Gate-only keeps the identical probability targets as hybrid with the student's own feature targets everywhere. Shuffled permutes teacher feature identities within eligible task and class, retaining the gating rule and targets.

Paired probability targets use the difference in the two Yes minus No margins, standardized within task using training data only. The two target probabilities add to one. Feature matching compares the direction of each final hidden-state change to other frozen changes, centered within task. In the selective arm teacher references use eligible training anchors only, excluding self similarity. The teacher still has to screen all training pairs. Teacher-free inference applies to every fitted adapter. Training uses frozen base parameters and updates 163,840 student adapter weights.

## Decision

Primary metric is both first tokens correct on a source pair, using greedy full-vocabulary predictions with exact capitalized Yes or No. This does not measure termination, long-form writing or unconstrained general reasoning. Secondary metrics include per-prompt accuracy and extraneous first tokens. Count the item once, average across seeds and resample whole paired items within task 10,000 times (fixed seed 2026). Report unadjusted 95% intervals conditional on the training data and the three seeds. Require positive lower bounds for hybrid against labels, self, dense, outputs, gate-only and shuffled on the primary metric to claim a distinct feature advantage. Also compare self-only. Check replication on transfer separately. Use within-task balanced samples and report task scores. Comparisons after examining these results remain exploratory.

As a prespecified diagnostic, measure subtracting the unlabeled mean Yes-minus-No margin for each task and instruction in disjoint folds, and the corresponding two-prompt difference. These methods require target samples or paired access. They are separate from the primary one-prompt test. Include the unmodified teacher and student. Compare their calibrated scores to adapted variants. Never use the scored item to set its threshold.

## Prior work and scope

Selective teacher help precedes this test in [SWITCH](https://aclanthology.org/2025.findings-naacl.206/) and [Rethinking Selective Knowledge Distillation](https://arxiv.org/abs/2602.01395). [Geometric representation matching](https://arxiv.org/abs/2509.25253) also predates this experiment. The objective here is to isolate feature alignment from answer guidance under matched instruction changes. This study makes no priority claim.
