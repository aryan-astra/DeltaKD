# DeltaKD · Pilot evaluation protocol

**Primary comparison** — Does matching a teacher’s change in sensitivity improve the fraction of complete schedule groups solved by the student, relative to training on the same answers?

This is the plan for the held-out evaluation. It was written **after** examining development results. It records this development history. We have not formally preregistered the study.

## Development history

The first prompt format put both options on the same line. Qwen3-1.7B picked A for all 2,640 schedule questions across training and validation. Only the linked rule mentioned minutes, enabling a simple keyword shortcut. The revised version puts each choice on its own line and gives both rules the original time and the offset. Those two changes were introduced together, so their individual contributions are unknown.

A single training seed on the revised data suggested better complete groups with DeltaKD. It also showed that high accuracy on individual questions can hide errors in a single branch. This motivated two exploratory arms that put extra weight on the hardest answer in each quartet. They are separate from the primary claim.

## Frozen inputs

| File | Rows | SHA-256 of UTF-8 JSONL with LF separators |
| --- | ---: | --- |
| Development | 2,768 | `63ae23550b3b7e90152647874fef91001b16fba50eee57e192bdbaefa10506d1` |
| Evaluation | 1,188 | `500569a9efa109743f5dca7f7cf05b3fa04f2310067ae420089af6e76581ab1e` |

**Schedules.** One group combines three fields, two policies and two requests. The 180 training, 40 validation and 80 test groups have distinct initial time pairs, with two wording families per split. The room never changes. The alternatives include the correct time. A model can sometimes choose the other option without doing time arithmetic. Results describe constrained selection under these templates.

**MultiWOZ 2.4.** Each split has 64 replacements and 64 unchanged turns. Each item supplies the previous value, three dialogue turns and two choices. Replacements use the true revised target as the alternative. Unchanged turns use a distractor drawn from the validation vocabulary. This construction can make lexical matching effective. Dialogue IDs are disjoint. Report accuracy on these selected items independently of the full dialogue state tracking task. [Dataset and corrections](https://aclanthology.org/2022.sigdial-1.34/).

**SuperGLUE COPA.** Evaluate all 100 labeled validation items once per frozen model using their original answer order. A correct choice earns one point. This external check concerns cause and effect. The public split may have appeared during pretraining. The run produces no hidden-test leaderboard score. [Benchmark](https://super.gluebenchmark.com/tasks).

## Training and comparisons

All fine-tuned students start from the same Qwen3-0.6B checkpoint. Qwen3-1.7B is frozen. Both use non-thinking chat templates, left padding, one question per field and two candidate next-token logits. The larger logit wins, with ties going to A. The accuracy of unrestricted generation remains untested.

- One epoch over 540 training quartets, three quartets per optimizer step. Match the shuffled order within each seed. LoRA rank 8, alpha 16, zero dropout, query and value projections. AdamW with learning rate 0.00015, weight decay 0.01 and gradient clipping at 1.
- Primary arms use seeds **42, 17 and 73**. Compare DeltaKD with answer-only cross-entropy (SFT). Use hidden state 21. Divide the gap by the larger of 0.01 and the root mean square teacher gap on the training set. Weight the mean squared discrepancy by 0.1. Retain every seed.
- Single-seed comparisons at 42 include an untuned student, teacher, explicit change labels, individual feature matching, matching both distances, matching teacher output probabilities and a shuffled teacher. Shuffling rotates teacher targets within each field and wording family so no example keeps its own signal.
- Exploratory hardest-answer arms replace mean answer loss with 75% mean loss and 25% maximum loss per quartet, averaged over quartets. Compare the same objective with and without DeltaKD.
- Save every optimizer step, raw A/B logits, normalized probabilities, model revisions, and GPU samples locally. Keep extraction and training time separate. Equal update counts do not imply identical compute or parameter counts.

### Amendment before held-out scoring

Reviewing the validation manifests exposed a scaling error in the original shuffled control. Its loss used the root mean square of both distances (0.02072) where the difference (0.01211) was required. This reduced the effective weight to about 34% of the intended value. We archived that validation run, excluded it from comparisons and corrected both the shuffled and hardest-answer gap branches. The primary runs used the intended scale throughout.

To check the strongest alternative seen on validation and isolate the role of pairing, we extended **separate distances** and **shuffled guidance** to seeds 17, 42 and 73. These are exploratory comparisons. All gap-based methods use the same normalizer up to rounding. Matching both distances uses their own scale. The primary comparison and the held-out inputs remain unchanged.

## Decision rules

1. Freeze all model variants before scoring the evaluation file. Use final adapters. Do not use test scores to select checkpoints, prompts or weights.
2. Count a schedule group only if **all 12** answers are correct. Also report question accuracy, missed changes and unnecessary edits. Compare each run with SFT at the same seed.
3. For the primary result, average paired score differences across the three seeds. Resample the same scenario groups across seeds to avoid treating repeated evaluation of one group as independent data. For transfer checks, cluster by dialogue or COPA item. Report individual seed results alongside conditional 95% bootstrap intervals.
4. Compare against shuffled signals and the teacher-free controls. A gain over SFT alone cannot establish that the exact teacher-to-example pairing mattered. Exploratory contrasts should be replicated before drawing causal conclusions.
5. If further tuning is motivated by the frozen results, use a fresh test set for the next study. The main limitations are the small number of seeds, shared prompt families within splits, possible pretraining exposure and narrow choice format.
