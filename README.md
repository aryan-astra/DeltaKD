<div align="center">

# DeltaKD

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

[Research question](#research-question) · [Method](#method) · [Related work](#related-work) · [Implementation](#implementation) · [Evaluation](#evaluation)

</div>

**When one instruction changes, which parts of the answer should change with it?**

DeltaKD investigates whether a small language model can learn this distinction from a larger model. The student learns the correct answers and studies how the teacher's internal representations shift across carefully matched instructions.

> **Research proposal** · The experiment below is planned. This repository currently contains the design. Training code, checkpoints and benchmark results are pending.

## Research question

A meeting starts at **10:00**. A review takes place at **09:00**. Someone moves the meeting to **11:00**. Should the review move too?

The original calendar looks identical under two different rules. Only one rule makes the review depend on the meeting.

| Rule for the review | Keep the meeting at 10:00 | Move the meeting to 11:00 |
| :--- | :---: | :---: |
| One hour before the meeting | 09:00 | **10:00** |
| Fixed at 09:00 | 09:00 | **09:00** |

The four cells are four independent prompts. A model that always keeps the review at 09:00 gets three answers right while missing the only change that matters. **We count the group as correct only when all four records are correct**, including the meeting time and unrelated details such as the room.

The research question is whether matching the teacher's **change in sensitivity to the instruction** improves this score beyond learning from the same answers or matching each example's features independently.

## Method

The **Δ** in DeltaKD represents a difference between two changes. **KD** stands for knowledge distillation, the process of training a smaller student with guidance from a larger teacher.

```mermaid
flowchart LR
    A["Four matched prompts"] --> B["Frozen teacher"]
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
\mathcal{L} = \mathcal{L}_{\mathrm{answer}} + \lambda\,\mathbb{E}_{\mathrm{group,field}}[(\Delta_S-\Delta_T)^2]
```

- $T$ is the frozen teacher and $S$ is the student. The answer loss is cross-entropy over the reference answer tokens. The reference values come from the underlying rules.
- Each model computes distances in its own feature space. Only a scalar per group and field is needed from the teacher for this loss, even when hidden vectors have different widths.
- The difference measures **magnitude**. It discards direction, and two wrong distances can still yield the correct difference. We therefore evaluate the generated answers and compare against matching both distances separately.
- Select the layer and the weight $\lambda$ on validation data. Check whether the teacher's signal distinguishes dependent fields from unrelated fields, including under paraphrases. A weak or inconsistent signal is a reason to reconsider the method.

</details>

## Related work

| Prior work | What it contributes | What DeltaKD will test |
| :--- | :--- | :--- |
| [DSDN](https://arxiv.org/abs/2302.08220) | Transfers information about dialogue fields and learns which fields update together. | Does comparing two rules help when identical starting values require different updates? |
| [Circuit Distillation](https://arxiv.org/abs/2509.25002) | Aligns representations of corresponding components across models. | Can a single distance difference per field provide useful supervision? |
| [CROP](https://arxiv.org/abs/2608.13387) | Uses meaningful prompt changes and paraphrases to identify important response tokens. | Does matching pre-answer feature changes improve complete records? |
| [EditPropBench](https://arxiv.org/abs/2605.02083) | Evaluates direct, downstream and unrelated edits in scientific manuscripts. | Can a compact model learn to distinguish these cases in structured records? |
| [Keep the Receipts](https://arxiv.org/abs/2612.18963) | Tracks why dialogue facts hold in an explicit dependency ledger. | How reliably can the student apply a stated rule without a ledger at inference? |

The proposed contribution is a controlled experiment on this particular training signal. Feature alignment, paired examples and dependency tracking all have precedents. Whether combining them this way improves reliability remains open.

## Implementation

The pilot will use a **Google Colab notebook**. The teacher and student will run in separate stages so they do not need to occupy GPU memory together.

| Stage | Planned approach |
| :--- | :--- |
| Data | Generate 300 matched groups, giving 1,200 scenarios before field queries. Vary times, offsets, wording, field order and irrelevant details. Compute expected values with a deterministic rule engine. |
| Teacher | Run [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) with thinking disabled. Check its answers against the rules and compare it with the starting student before training. Cache training signals separately for each comparison. |
| Student | Tune [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with [LoRA](https://arxiv.org/abs/2106.09685) and thinking disabled. Keep the four prompts for each field together when computing the loss. |
| Inference | Generate each field independently. Assemble the record without correcting predictions or copying protected values in code. Count missing or invalid values as errors. |
| Recovery | Save model revisions, data splits, run settings and resumable checkpoints. [Free Colab resources](https://research.google.com/colaboratory/faq.html) vary, so measure peak memory and step time before scaling up. |

## Evaluation

### What counts as success?

The primary measure is **complete-group accuracy** on unseen scenarios. A group passes only if every field in each of its four records matches the reference. We will also report missed updates, unintended changes and invalid outputs separately.

Split by underlying scenario and wording family **before** generating variants. Keep each group in one split. Use validation examples to choose settings, then freeze them before the final test.

### What will we compare?

| Experiment | What the student learns from |
| :--- | :--- |
| Untuned student | Original checkpoint, with no additional training |
| Answer supervision | Correct answers for all four prompts |
| Explicit change labels | Correct answers plus a rule-generated label indicating whether each field changes |
| Standard feature alignment | Correct answers plus a learned projection that matches student features to teacher features on individual prompts |
| Separate distances | Correct answers plus the teacher's linked and fixed distances matched individually |
| **DeltaKD** | **Correct answers plus the difference between those distances** |

Use the same starting student, training examples, update budget and decoding settings across trained variants. Include the frozen teacher as a reference. Repeat with multiple seeds and report uncertainty by resampling whole test groups.

### Where will we test?

- **Controlled schedules** measure whether the student follows dependencies it has never seen in exactly that wording. This is the primary benchmark.
- **[MultiWOZ 2.4](https://aclanthology.org/2022.sigdial-1.34/)** provides a separate check on human booking dialogues. Select corrections and unchanged turns using criteria fixed on validation data. Supply the previous annotated state and dialogue through the current request. Score edited and preserved fields separately. This dataset does not directly label the scheduling rules above.
- **[TinkerBench](https://thinkingmachines.ai/news/tinkerbench/)** informs the evaluation design. We borrow its emphasis on held-out quality and cost. TinkerBench evaluates fine-tuning agents, so these experiments will report their own scores.

### What will we report?

Report accuracy alongside teacher preprocessing time, student training time, peak GPU memory, cache size and inference latency per complete record on the same hardware. Count every field query in latency measurements.

The central test is whether the extra teacher computation earns a measurable improvement over cheaper alternatives. If simple change labels work just as well, that result matters for choosing how to train a small model.
