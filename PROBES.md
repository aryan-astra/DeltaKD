# Supplementary checks for the [robustness study](ROBUSTNESS.md)

These descriptive checks were motivated by the teacher's training predictions. They do not change the primary comparison or the four criteria for interpreting it. The teacher and student checkpoints stay fixed.

## What changes when we reverse the options?

In the training file each schedule has two different phrasings and two different answer orders. Comparing those two views directly confounds wording with position. The additional teacher pass presents **each exact wording in the opposite answer order**. It uses the same model revision, layer, seed, input order and batch size as the initial teacher pass. The training prompts are the basis of the analysis. No coefficients are fitted. A separate remote cache protects the teacher features used for training.

- Match answers by chosen **value**, so flipping from the letter A to B while selecting the same time is correct behavior.
- Measure the fraction of questions that change value, success when a review must move with its meeting, and complete success on the four decisions in both answer orders.
- Measure how the teacher's hidden response changes with option order for the same wording. Separately, average the two orders before comparing the two wordings for a schedule. The two measures summarize different interventions. Neither estimates a causal contribution to student learning.
- Treat the 96 underlying training schedules as the sampling units. These are exploratory diagnostics of the teacher.

## How much did the student learn?

Score both the unadapted student and the frozen teacher on the same 6,244 evaluation prompts used for the 15 adapters. Each reference model is scored once. Present the same calendar outcomes and the separate COPA validation result. A single model has no variation across training seeds to estimate. These checks are descriptive. The training effect of matching teacher signals remains the comparison of Bridge against Consistency and Permuted.

## Reproduction

Run after the primary study with the original teacher outputs still available locally. Use a free Colab runtime with the same dependencies. The two reference passes require the held-out input file only.

```sh
uv run --no-sync python -m deltakd.order_probe prepare
uv run --no-sync python scripts/colab.py --session deltakd-robust --probe --timeout 3200 --name swapped --data artifacts/probe/data/swapped.jsonl -- --method teacher --eval-batch 40
uv run --no-sync python scripts/colab.py --session deltakd-robust --probe --timeout 3200 --name untuned --data artifacts/robust/data/heldout.jsonl -- --method base --eval-batch 40
uv run --no-sync python scripts/colab.py --session deltakd-robust --probe --timeout 3200 --name large --data artifacts/robust/data/heldout.jsonl -- --method teacher --eval-batch 40
uv run --no-sync python -m deltakd.order_probe report
uv run --no-sync python -m deltakd.references
```

Each invocation stores a separate run under `artifacts/probe/`. Keep the per-case records and raw captures local.

## Additional measurements from frozen models

Run [the exploratory inference checks](RETRY.md) with their separate cutoffs. The teacher interaction and geometry scripts use training inputs only and require both teacher caches. The format script requires the teacher already cached in Colab. It scores 128 validation questions under eight presentation conditions. The position of the original value and the letter representing it vary independently. Use the verified [decision models recipe](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/decisions/) as background for the prefixed format.

```sh
uv run --no-sync python -m deltakd.interaction
uv run --no-sync python -m deltakd.geometry_probe
uv run --no-sync python scripts/colab.py --session deltakd-robust --format-probe --timeout 600 --name format --data artifacts/robust/data/mirrored.jsonl
uv run --no-sync python -m deltakd.format_report
```

The [evidence review](EVIDENCE.md) describes prior work and interpretation limits. Geometric correlations are descriptive. A strong response to a change can accompany a wrong answer. The label-format comparison includes both new displayed labels and a prefilled prefix. It cannot determine the independent effect of either component.
