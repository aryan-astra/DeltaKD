# DeltaKD experimental findings

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

The most useful result concerns compute. On the [public TinkerBench contract task](https://github.com/thinking-machines-lab/tinkerbench/tree/ecfd46f751729b53bcdff19cbdfd5e91e2526a2a/tasks/contract-clauses) a small model only needed to read 404 of 4,885 candidate sentences to reproduce the full system’s 1,223 answers. The time for the whole set fell from **70.49 s to 12.00 s**. Whether the teacher improves the student is a separate research question. The matched controls did not show a reliable improvement.

## The comparison that matters

A trained linear retriever proposes sentences. The student can adjust each score by a limited amount. When the biggest allowed adjustment cannot change which side of the threshold a sentence falls on, the system skips the student. See the [implementation](scripts/contract_demo.py), [timing protocol](GATE.md) and [replication guide](CONTRACTS.md).

| Fixed-shape pipeline | Candidates sent to Qwen3-0.6B | Run 1 | Run 2 | Mean | Raw F1 |
|---|---:|---:|---:|---:|---:|
| Full correction | 4,885 | 66.81 s | 74.17 s | 70.49 s | 65.78 |
| Selective correction | 404 | 11.91 s | 12.08 s | 12.00 s | 65.78 |
| Correction disabled | 0 | 5.40 s | — | 5.40 s | 65.73 |

The four neural runs have the same answer-file SHA-256, `e684b1a87a26e274948677583a361f4bbae46a628fd7c261b4d42f4538bca0a3`. Elapsed time includes text retrieval, formatting, tokenization, inference and assembly of exact quotes on one warm Tesla T4. Loading weights, disk access and grading were excluded. This is a **5.87×** improvement in batch processing time compared with evaluating every candidate. Peak GPU allocation remained close to 1.5 GiB. The time measurements are descriptive, with two repetitions per neural mode.

The correction found 635 of 1,001 labeled passages compared with 619 when switched off. It also returned more irrelevant words. Its F1 advantage over disabling it was just +0.05 points (paired 95% interval −0.69 to +0.85). For matching the full neural output, selective execution is preferable on this workload. If only aggregate F1 and cost matter, the simpler system is competitive.

This efficiency study was designed after seeing grading results. It is an engineering measurement on reused examples. The bound guarantees identical decisions for identical component scores under the clipped rule. It does not guarantee equality to an unrestricted model on new inputs. Initially, variable batch shapes changed two decisions in half precision. The fixed-shape experiment above addressed this and included retrieval costs. The two runs used different timing scopes.

## Does the larger model add value?

| Contract pipeline | Held-out F1 |
|---|---:|
| Retrieval with its own tuned cutoff | 65.43 |
| Retrieval + frozen student | 63.34 |
| Retrieval + frozen teacher | 65.91 |
| Labels alone, neural classifier | 64.96 |
| Matched teacher features | 64.87 |
| Reassigned teacher features | 64.88 |
| Student’s own features | 64.66 |
| Pair ranking trained from labels | 65.85 |
| Pair ranking from teacher residuals | 65.78 |
| Within-type shuffled teacher residuals | 65.27 |
| Student residuals | 65.33 |

The teacher residual is the part of a teacher preference between two candidate sentences that a linear prediction from the retrieval score difference leaves unexplained. The student learns a linear projection of the difference between their hidden representations. The teacher is absent during deployment. The comparison to the frozen student improved by 2.44 F1 points [0.91, 4.00], but the stronger ranking control trained on labels scored 0.07 points higher than the teacher version. The teacher-minus-label interval was [−0.72, +0.65]. The comparisons resample the same 90 contracts 10,000 times and are exploratory. No correction was applied for multiple comparisons.

For context, the highest [published untuned reference](https://github.com/thinking-machines-lab/tinkerbench/blob/ecfd46f751729b53bcdff19cbdfd5e91e2526a2a/tasks/contract-clauses/tests/scoring.json) is 66.68 for Qwen3.8-27B. The task data and raw scorer match. Our model choices, external retrieval and training environment differ from the official rules. We cannot infer a TinkerBench agent score, a price advantage or a leaderboard position.

## Calendar experiments

* On 64 calendars with six unseen phrasings, direct fine-tuning passed all eight review checks 18.40% of the time. Consistency scored 7.73%, Bridge with teacher features 4.25% and a mismatched control 4.17%. The prespecified [criteria](ROBUSTNESS.md) failed. Exchanging answer positions changed the teacher’s choice on 537 of 768 training review questions.
* Averaging six supplied paraphrases raised direct fine-tuning to 44.79%, versus 18.40% for the average single wording. This post hoc gain cost six model calls per decision. One style scored 78.13% alone.
* The [rule-first study](POLICY.md) eliminated order sensitivity by construction. On 96 fresh calendars it scored 2.78% for the matched head versus 8.33% for labels alone and 6.60% for direct scoring. The match showed no advantage over reassignment. The [dialogue transfer check](DIALOGUES.md) also exposed poor generalization, with at most 1.59% complete dialogues across the five training methods.

## What a stronger replication would test

Freeze the cap, ranking head and retrieval threshold before evaluating another document collection. Include the zero-correction control, labels-only head and unbounded student. Report recall, extra words, cost and exact output agreement across hardware. Dynamic inference is established research. This pilot establishes a measured result in this pipeline and makes no priority claim.
