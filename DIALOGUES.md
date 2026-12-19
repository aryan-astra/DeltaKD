# Transfer to explicit dialogue revisions

The [calendar study](ROBUSTNESS.md) tests a dependency between two dates or times. This supplementary test asks a different question. After fine-tuning, can the same student detect which detail a user corrects in a new domain while preserving a second detail? We prepared these inputs while the calendar assessment was running and before scoring any models on the dialogues.

## Source and scope

[Google's Schema-Guided Dialogue dataset](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) contains human paraphrases of simulated conversations. [SGD-X](https://arxiv.org/abs/2110.06800) provides alternate schema descriptions. These are public records that could appear in pretraining. We use the original test split with our own filters, prompts, answer choices and scoring. The resulting score is not an official SGD dialogue-state tracking score.

The [converter](deltakd/schema_transfer.py) pins the source revision and verifies its file hashes. We constructed the filter on development examples. It requires the same service, intent and fields across a correction, a single explicit edit, and support in surrounding dialogue annotations. A subsequent assistant record helps verify the label. It does not appear in the question. We excluded a public test example inspected during research.

| Sampling step | Count |
| --- | ---: |
| Test conversations | 4,201 |
| Eligible before matching | 237 |
| Matched dialogue pairs | 42 |
| Selected dialogues | 84 |
| Services | 12 |
| Questions per model | 672 |

Within each matched pair the same two fields trade places. For example, one user changes the time and preserves a date, while the other changes the date and preserves the time. Every dialogue has a keep and a change question, two field descriptions (v1 and v5) and two option orders. The user wording stays fixed. One service supplies 13 of the 42 pairs.

The simple [numeric cue](deltakd/schema_transfer.py) predicts change when the old value and the request either both contain a number or both lack one. It solves 400 of 672 items and 18 of 84 dialogues. A field alone cannot beat 50% individual accuracy in this matched set. Uncontrolled cues can remain, particularly value types. The benchmark only measures explicit revisions.

## Decision and analysis

Use the same 15 frozen adapters from the calendar experiment, plus the original student. Record the fraction of dialogues with eight correct decisions, each action's accuracy and value changes under reordering and rewording. The [analysis](deltakd/schema_report.py) resamples all 42 matched pairs jointly across methods and seeds 10,000 times. The intervals condition on these questions and training seeds. All these comparisons are exploratory. They leave the original primary decision unchanged.

The exact test file SHA-256 is `65f7f666ff3fba1b3cb021d4ccc3a4d15ee1231a563c24d595d10c9d8fc5af5c`.

```sh
uv run --no-sync python -m deltakd.schema_transfer --split dev
uv run --no-sync python -m deltakd.schema_transfer --split test
uv run --no-sync python scripts/colab.py --session deltakd-robust --schema --timeout 3200 --name untuned_schema --data artifacts/schema/data/heldout.jsonl -- --method base --eval-batch 48
uv run --no-sync python scripts/colab.py --session deltakd-robust --schema --timeout 3200 --name trained_schema --data artifacts/schema/data/heldout.jsonl -- --evaluate plain/plain_17 fit17/mirror fit17/consistency fit17/bridge fit17/permuted plain/plain_42 fit42/mirror fit42/consistency fit42/bridge fit42/permuted plain/plain_73 fit73/mirror fit73/consistency fit73/bridge fit73/permuted --eval-batch 48
uv run --no-sync python -m deltakd.schema_report
```

Run the two inference commands before releasing the Colab session that holds the frozen students. The converter retains attribution, original file digests, license and conversion details beside the data. The adapted dialogue material is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit Google, Rastogi et al. and Lee et al. Changes include selection of reciprocal examples, whitespace normalization, reduced context and binary choices under reordered labels and alternate descriptions.
