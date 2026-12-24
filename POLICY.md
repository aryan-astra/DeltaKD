# Follow-up experiment · Reading the rule before selecting a value

This design follows the negative [Bridge result](ROBUSTNESS.md). Averaging multiple wordings in a post hoc [analysis](deltakd/wording.py) helped the original methods but required additional prompts. Swapping time options changed the teacher's selected value on 537 of 768 training review questions. We therefore separate understanding the rule from calculating the answer. The follow-up choices below were fixed before any model scored the new challenge. This is an internal record.

## Questions

1. **System comparison.** On new wordings, does the small student with a learned rule classifier and a deterministic calendar executor outperform Plain, the strongest original single-pass method? Report every method. The prespecified system contrast is Matched minus Plain on complete review decisions.
2. **Attribution.** Does matching the larger model's internal change add anything beyond the same classifier fitted to labels, a reassigned signal or the student's own features? Only credit the teacher if Matched beats Labels, Mismatch and Self with paired 95% lower bounds above zero for every comparison. Report any reversals across seeds.
3. **Cost.** Count a separate model call per policy at deployment, even though this offline evaluation reuses identical decisions across the keep/move requests and the two answer orders. Report required changes and preservation separately. A gain in complete decisions can hide a regression when the review should move.

## A narrow interface

Each question has a facts line, a rule specifying a time interval in minutes, a request with the final meeting time last, a field query and two distinct options. The [executor](deltakd/executor.py) handles only this grammar. It receives text plus one predicted bit. It extracts the old times, room and requested time. For a linked review it adds the change in meeting time. For a fixed review it retains the original time. It maps the computed value back to the options.

The classifier receives only the rule and a fixed question about whether the review must move. It never sees the candidate times as a list. The model sees the rule's own clock time and interval. The parser uses the same interface in both conditions. At evaluation no row metadata, other wording, opposite rule or correct answer is passed to the predictor. The new system has a strong structural advantage over direct A/B scoring. Answer order invariance follows from the interface. It is not evidence of general reasoning, arithmetic learned by a model, or robust unrestricted dialogue.

## Controlled training

Use the original 96 training schedules, each written two ways. Extract both opposing policies per wording, giving 384 labeled input rows from eight training families. Freeze both original Qwen3 checkpoints. Use the hidden state at index 21, final prompt position, in non-thinking mode. No teacher completions are used. The student representation is unit normalized, centered on training rows and divided by one global root mean square. A 64-unit GELU layer and binary logit predict whether the review follows the meeting. A separate linear map is discarded after training.

For each pair, subtract the normalized fixed representation from the normalized linked representation and normalize this difference. Assign the resulting direction to the linked input and its negative to the fixed input. Unlike the initial scalar, this target changes sign under a rule swap. Pair construction uses the supplied labels, which motivates the controls below.

| Model | Target beyond binary cross-entropy |
| --- | --- |
| Labels | None |
| Matched | Signed teacher direction for the same pair |
| Mismatch | Teacher directions from other wording families reassigned bijectively, with correct signs |
| Self | Student's own signed direction with zero padding to the same width |

Add 0.25 times mean cosine distance for each feature arm. Initialize identically within seeds 17, 42 and 73. Run 96 full-batch AdamW steps at 0.001, weight decay 0.01 and norm clipping at 1. No early stopping or tuning on validation or test. Also show frozen Yes/No scores from each unadapted model with the same executor. Reuse the three Plain checkpoints for direct scoring under their original input format.

## Fresh test

[Generation](deltakd/policy_data.py) excludes the 556 earlier initial schedules. The 96 new starting calendars are distinct. Each of 12 vocabulary blocks has two constructions, and each construction has four schedules. Within a construction we exchange two noun phrases to reverse the rule, retaining the same word counts. The protected property is mentioned first in half the constructions. Initial review position, direction of movement and request position are balanced within each construction. The wordings were authored for the project. No independent annotation is claimed.

Each calendar passes if all four review decisions are correct in both option orders. For the executor, this requires classifying both rules correctly. The two keep cases follow by arithmetic. A predictor using only word frequencies has identical inputs for the conflicting rule pair and cannot pass both. A second diagnostic reports correct decisions across the other fields. Score the original 64 schedules and 16 development schedules separately as exploratory reuse, with no model selection.

Average over the three fixed seeds. Resample whole vocabulary blocks (12 units) with replacement 10,000 times, keeping their eight schedules, all arms and seeds together. Use percentile intervals with RNG seed 42. The blocks share task structure and were not sampled from real users. Intervals describe this collection only. All secondary analyses are exploratory.

| Input | SHA-256 |
| --- | --- |
| Labeled training | `f90ba1cc594cf37c818e2159b88752bfcacd9a225c47c0a9089cd2fff1b62bce` |
| Unlabeled query file | `1469f8a3df268f432d8ab123e98de84e40fbd1db4de92836fc652cec17747e04` |
| Fresh full questions | `bc7c113ce3f72f5927bba095c44dca46a9c2635cdb8da46be629ddda9163905b` |

## Reproduction

Use the same Colab environment and frozen students as the [dialogue check](DIALOGUES.md). The [readout](scripts/readout.py) uses the pinned models from the local Hugging Face cache. Fit sees only training rows. Score verifies the fitted file digest and sees only opaque keys and rule text. Direct scoring uses separate complete prompts.

```sh
uv run --no-sync python -m deltakd.policy_data
uv run --no-sync python scripts/colab.py --session deltakd-robust --readout --name fit_rules --data artifacts/policy/data/train.jsonl -- fit
uv run --no-sync python scripts/colab.py --session deltakd-robust --readout --name score_rules --data artifacts/policy/data/queries.jsonl -- score
uv run --no-sync python scripts/colab.py --session deltakd-robust --policy --name direct_rules --data artifacts/policy/data/challenge.jsonl -- --evaluate plain/plain_17 plain/plain_42 plain/plain_73 --eval-batch 48
uv run --no-sync python -m deltakd.policy_report
```
