<div align="center">

# DeltaKD

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

[DeltaKD-20 results](scripts/transfer_study/README.md) · [Results notebook](docs/transfer/Results-DeltaKD.ipynb) · [Learning method](scripts/transfer_study/METHOD.md) · [Verify on Colab](scripts/transfer_study/confirmation/RUN.md)

[Earlier experiments](FINDINGS.md) · [Contract task and demo](CONTRACTS.md) · [Selective inference](GATE.md)

[Research question](#research-question) · [Method](#method) · [Related work](#related-work) · [Evaluation](#evaluation) · [Run the pilot](RUNBOOK.md) · [Robustness study](ROBUSTNESS.md)

</div>

## DeltaKD-20

**Can a smaller model recognize duplicate questions more reliably by learning from a teacher’s internal features?** We trained a classifier on the first 20 blocks of Qwen3-0.6B using internal representations and answer scores from Qwen3-1.7B. The student uses one prompt and runs without the teacher.

On a fresh, custom sample of 34,816 text pairs, the aligned student averaged **80.11%** across three sources and three label budgets. Learning from teacher scores alone averaged **79.11%**. On the duplicate-question subset, the false-match rate fell from **24.29% to 20.71%**. That error breakdown is exploratory. A proposed adaptive rule failed its planned comparison, and the student has no established overall advantage over a teacher calibrated with the same labels.

[Results, limitations and uncertainty](scripts/transfer_study/README.md) · [First held-out study](scripts/transfer_study/PRIMARY.md) · [Research and data](scripts/transfer_study/RESEARCH.md)

## Original pilot

**When one instruction changes, which parts of the answer should change with it?**

DeltaKD investigates whether a small language model can learn this distinction from a larger model. The student learns the correct answers and studies how the teacher's internal representations shift across carefully matched instructions.

> **Research pilot** · Qwen3-1.7B → Qwen3-0.6B · One Colab GPU · Three matched training seeds
>
> The repository includes the [training code](deltakd/experiment.py), [result checks](deltakd/audit.py) and an [interactive lab dashboard](dashboard.html). The pilot measures how consistently a model selects the right value from two choices. Free-form editing remains an open question.

## Research question

On a [public contract extraction task](CONTRACTS.md), the student read 404 of 4,885 candidate sentences and reproduced all 1,223 full-pipeline answers. Processing time averaged **12.00 seconds versus 70.49 seconds** on a warm Colab T4. Turning the neural correction off entirely took 5.40 seconds and scored only 0.05 F1 points lower. [Results and limitations](FINDINGS.md)

The original calendar experiments test whether matching a teacher improves the reliability of edits. See the [controls](PROBES.md), [dialogue transfer](DIALOGUES.md), [rule-first follow-up](POLICY.md) and [related research](EVIDENCE.md).

A meeting starts at **10:00**. A review takes place at **09:00**. Someone moves the meeting to **11:00**. Should the review move too?

The original calendar looks identical under two different rules. Only one rule makes the review depend on the meeting.

| Rule for the review | Keep the meeting at 10:00 | Move the meeting to 11:00 |
| :--- | :---: | :---: |
| One hour before the meeting | 09:00 | **10:00** |
| Fixed at 09:00 | 09:00 | **09:00** |

Each cell describes one situation. We ask three independent questions about the meeting time, review time and room. A model that always keeps the review at 09:00 gets three answers right while missing the only change that matters. **We count the group as correct only when all four records are correct**, including the meeting time and unrelated details such as the room.

The research question is whether matching the teacher's **change in sensitivity to the instruction** improves this score beyond learning from the same answers or matching each example's features independently.

## Method

The **Δ** in DeltaKD represents a difference between two changes. **KD** stands for knowledge distillation, the process of training a smaller student with guidance from a larger teacher.

```mermaid
flowchart LR
    A["Four prompts per field"] --> B["Frozen teacher"]
    A --> C["Reference answers"]
    B --> D["Feature change per field"]
    C --> E["Train the student"]
    D --> E
    E --> F["Student alone"]
    classDef learned fill:#ddf4ff,stroke:#218bff,color:#0a3069
    classDef output fill:#dafbe1,stroke:#2da44e,color:#116329
    class D learned
    class F output
```

1. **Build a group.** Cross two rules, linked and fixed, with two requests, keep and move. Hold the initial values and all unrelated facts constant.
2. **Ask for one field at a time.** Append the field question after the complete instruction. Read a hidden vector at the final prompt token, before the model sees any answer. This keeps earlier answers from giving away later ones.
3. **Measure each change.** For the same field, compare the model's vectors before and after the requested move under each rule. Subtract the fixed-rule distance from the linked-rule distance.
4. **Train the student.** Reward the correct answer in every case and penalize disagreement with the teacher's difference. At evaluation time, the student answers alone.

<details>
<summary><strong>Training objective and design choices</strong></summary>

For model $m$ and rule $r$, let $h_{m,r,a}$ denote the selected hidden vector for action $a$ in one group and field. Compute the cosine distance between the two actions within each model.

```math
d_{m,r} = 1 - \cos(h_{m,r,\mathrm{keep}}, h_{m,r,\mathrm{move}})
```

```math
\Delta_m = d_{m,\mathrm{linked}} - d_{m,\mathrm{fixed}}
\qquad
\mathcal{L} = \mathcal{L}_{\mathrm{answer}} + 0.1\,\mathbb{E}_{\mathrm{group,field}}\left[\left(\frac{\Delta_S-\Delta_T}{s}\right)^2\right]
```

- $T$ is the frozen teacher and $S$ is the student. The answer loss is cross-entropy over the two candidate logits for A and B. The reference values come from the underlying rules.
- Each model computes distances in its own feature space. Only a scalar per group and field is needed from the teacher for this loss, even when hidden vectors have different widths.
- The signed difference tells us which rule produced a larger shift. It discards the direction of each vector change. Two incorrect distances can yield the correct difference, so we also train a student to match both distances separately.
- Both models use hidden state 21 at the last token of the non-thinking chat prompt. The scale $s$ is the root mean square of training-set teacher differences, floored at 0.01. The [signal analysis](deltakd/signals.py) checks how this quantity varies by field.

</details>

## Related work

| Prior work | What it contributes | What DeltaKD tests |
| :--- | :--- | :--- |
| [DSDN](https://arxiv.org/abs/2302.08220) | Transfers information about dialogue fields and learns which fields update together. | Does comparing two rules help when identical starting values require different updates? |
| [Circuit Distillation](https://arxiv.org/abs/2509.25002) | Aligns representations of corresponding components across models. | Can a single distance difference per field provide useful supervision? |
| [CROP](https://arxiv.org/abs/2608.13387) | Uses meaningful prompt changes and paraphrases to identify important response tokens. | Does matching pre-answer feature changes improve complete records? |
| [EditPropBench](https://arxiv.org/abs/2605.02083) | Evaluates direct, downstream and unrelated edits in scientific manuscripts. | Can a compact model learn to distinguish these cases in structured records? |
| [Keep the Receipts](https://arxiv.org/abs/2612.18963) | Tracks why dialogue facts hold in an explicit dependency ledger. | How reliably can the student apply a stated rule without a ledger at inference? |

The contribution under investigation is a controlled experiment on this particular training signal. Feature alignment, paired examples and dependency tracking all have precedents. Whether combining them this way improves reliability remains open.

## Implementation

The teacher processes the training prompts once. The student then trains on the stored signals and answers computed from the rules. A mistaken teacher answer never replaces a reference label.

| Stage | Implementation |
| :--- | :--- |
| Prepare | [Generate](deltakd/schedules.py) 300 groups with separate wording families for training, validation and testing. Keep every variation of a schedule together. |
| Extract | Run [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) on 2,160 training questions. Save feature vectors, A/B scores and 540 pairs of distances. The extra vectors support comparison methods. |
| Tune | Train [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) using [LoRA](https://arxiv.org/abs/2106.09685) on query and value projections. Keep four related prompts together. Each step includes three such sets. One pass takes 180 optimizer steps. |
| Freeze | [Check](deltakd/freeze.py) the dataset hashes, training order and starting losses. Record the adapter digests before evaluation. Verify that the held-out run restored the same weights. |
| Score | Compare the next-token scores for A and B with thinking disabled. The student runs by itself. Each field is scored separately, with no post-processing to repair answers. |

## Evaluation

### Original pilot

**Primary outcome** · A schedule group passes only if all 12 choices are correct. The test uses 80 unseen groups. We also measure individual accuracy, missed changes and unnecessary edits. The [protocol](PROTOCOL.md) documents the earlier prompt failure, the corrected shuffled comparison and the limits of this task.

| Comparison | What it tests | Seeds |
| :--- | :--- | :---: |
| **DeltaKD vs answer-only training** | Does a teacher's change in sensitivity add value beyond correct answers? | 3 |
| Separate distances | Would matching both changes individually work just as well? | 3 |
| Shuffled signals | Does matching each example to its own teacher signal matter? | 3 |
| Change labels | Can an inexpensive rule-generated label give the same benefit? | 1 |
| Feature matching | What if a learned projection matches the teacher on each prompt independently? | 1 |
| Teacher probabilities | What if the student matches the teacher's relative confidence in A and B? | 1 |
| Hardest answer, with and without DeltaKD | Does emphasizing the most difficult choice in each set improve complete groups? | 1 |

The original teacher and untuned student provide reference scores. Only the first comparison on controlled schedules is primary. The [paired analysis](deltakd/primary.py) averages differences across seeds 17, 42 and 73. It resamples the same groups across seeds 10,000 times. Its intervals describe uncertainty over examples conditional on the three training runs.

### Robustness study

An earlier dataset let a simple rule distinguish the two policies by sentence length. The [follow-up experiment](ROBUSTNESS.md) matches rule lengths, changes the phrasing and reverses the answer choices. For each wording, the model must get all four review decisions right in both answer orders.

We compare five training methods on 64 new schedules across three seeds. The key comparison isolates what the teacher adds to a student already trained to agree across wordings. A second control deliberately assigns each example a different teacher signal. The [analysis](deltakd/robust_report.py) reports separate scores for changing the right value and leaving a fixed value alone.

### External checks

- **[Balanced COPA](https://huggingface.co/datasets/pkavumba/balanced-copa)** · We reserve 399 pairs from the public training split for a [separate check](deltakd/transfer_report.py) against the untuned student. A pair passes only when the model solves both cause-and-effect questions. This adapted score is specific to the study.

- **[MultiWOZ 2.4](https://aclanthology.org/2022.sigdial-1.34/)** · The [adapted test](deltakd/multiwoz.py) uses 128 choices across 115 dialogues. Half require replacing a field, half preserving it. The score measures field selection. Full dialogue-state tracking requires a different evaluation.
- **[SuperGLUE COPA](https://super.gluebenchmark.com/tasks)** · The [loader](deltakd/copa.py) verifies the source archive and keeps all 100 labeled validation questions in their original answer order. This checks cause-and-effect choices after fine-tuning. It yields a public validation score only.
- **[TinkerBench](https://thinkingmachines.ai/news/tinkerbench/)** evaluates training agents. We used the original data builder and raw scorer for its public contract task. Our custom Colab pipeline has no official agent rank.

### Reproduce the pilot

```sh
uv sync --frozen --extra report
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync python scripts/office.py
```

Open [the local lab](http://127.0.0.1:8765/) and follow the [Colab runbook](RUNBOOK.md) in a second terminal. The server displays measurements as the CLI receives them. Select a desk to inspect its recorded task, replay GPU samples or compare methods on the scoreboard. Desk assignments are a separate project log.

The local `artifacts/` directory holds datasets, checkpoints, per-step losses, per-question predictions, telemetry and reports. The [reporting tools](deltakd/contrast.py) produce CSV, PNG and SVG comparisons, and the dashboard can be saved as one offline HTML file. Report extraction time separately from student training. Batched scoring time measures throughput and cannot establish interactive latency.
