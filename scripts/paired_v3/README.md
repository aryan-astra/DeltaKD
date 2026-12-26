# DeltaKD · One-prompt transfer

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

## Decision

Use the **one-prompt score projection** for the small paraphrase demo. The larger Qwen3-1.7B answers two opposite questions during training. A linear classifier on frozen Qwen3-0.6B features learns to predict the difference in the teacher's Yes/No scores. At inference, the student reads both sentences together once. Its extra classification weights take 99,838 bytes for both prompt budgets and all three calibration sources combined. The Qwen3-0.6B base model is still required.

This is a custom test of short English paraphrase decisions. It excludes sentiment, general instruction following and free-form generation. Compare models within a column. The earlier six-source average used a different task mix.

| Method | First sample, 1,920 | Reserved sample, 2,400 |
|---|---:|---:|
| Student alone, one prompt | 62.29% | 63.67% |
| Earlier two-prompt feature blend | 64.17% | 65.29% |
| Earlier two-prompt score blend | 65.26% | 66.46% |
| New two-prompt feature correction and blend | 66.66% | 68.36% |
| Matched student correction and blend | 67.21% | 69.43% |
| Two-prompt score projection | 69.32% | 70.42% |
| **One-prompt score projection** | **69.11%** | **70.79%** |
| Larger teacher, two prompts | 74.06% | 74.00% |

## What the comparisons establish

1. **The original feature hypothesis failed.** The first [plan](PLAN.md) compared two equally wide corrections to a score predictor. One learns the remaining errors from reconstructed teacher states. The control learns them directly from student states with the same labels. The feature version trailed by 0.55 percentage points, with a paired 95% interval of −1.43 to +0.31. On the reserved set it trailed by 1.06 points. Shuffling the teacher features within source did not reliably hurt. Keep this negative result.
2. **A single prompt was sufficient within the chosen tolerance.** Seeing the unblended score projections in the first sample led to a [separate validation plan](VALIDATION.md). No weights or calibration statistics changed. On the reserved pairs the difference for one versus two prompts was +0.375 points, with a 95% interval from −0.79 to +1.54. The lower bound cleared our chosen −2 point limit. The interval includes zero, so neither prompt budget has established superior accuracy.
3. **The stronger result depends on additional teacher data.** The one-prompt projection beat the earlier feature blend by 5.50 points on the same reserved items, with an interval of +3.45 to +7.49. The new approach receives teacher scores on 384 extra unlabeled target pairs. The earlier heads only used those examples for student-side calibration. The difference cannot be attributed solely to dropping one prompt.
4. **Four layers provided little additional value here.** One-prompt projection from only the final student layer reached 70.63%. The four-layer difference was +0.17 points with an interval of −1.04 to +1.38. This comparison was secondary.

| Reserved source | Pairs | One prompt | Two prompts | Teacher |
|---|---:|---:|---:|---:|
| Quora | 800 | 69.75% | 71.00% | 67.38% |
| PAWS | 800 | 63.75% | 64.75% | 69.63% |
| Redis synthetic pairs | 800 | 78.88% | 75.50% | 85.00% |

The aggregate result hides a trade-off. One prompt helped most on Redis and trailed on the other two sources. The apparent Quora lead over the larger teacher is an exploratory subgroup comparison. All rates in the tables use locked predictions.

## Deployment checks

With six warm passes over the same 192 pairs on a Colab Tesla T4, alternating execution order, the median elapsed time fell from 2.508 s to 1.383 s. This is a **1.81× throughput improvement**. Timings include tokenization, batched forward passes and classification, with model loading excluded. One prompt used 14,053 input tokens versus 27,722. The test does not estimate single-request latency or whole-project training cost.

Converting the two exported projections to float32 changed zero cached decisions. In the smaller timed batch, live predictions differed from cache on two pairs for one prompt and one pair for two prompts. A subsequent full replay of the exported student produced **1,698/2,400 (70.75%)** with one prompt and **1,690/2,400 (70.42%)** with two. One single-prompt prediction changed and no paired predictions changed. The replay difference interval was −0.88 to +1.54 points. This replay checks implementation fidelity on the same data.

## When a hidden-state map reduces to a score predictor

Let X be the student design matrix, T the teacher's final-state difference after the same group centering and score scaling, and v its fixed Yes-minus-No output vector. For a ridge operator R = Xᵀ(XXᵀ + λI)⁻¹, the alignment followed by the teacher readout gives **(RT)v = R(Tv)**. A score-only target therefore suffices for this particular linear readout. This follows from matrix associativity.

On the 640 training and adaptation pairs, the explicit 4,096 × 2,048 map followed by the readout and a direct 4,096-element vector agreed to a relative error of 6.58 × 10⁻¹⁶ in float64. Replacing the reconstructed scores with the recorded GPU logits gave a relative difference of 1.56 × 10⁻⁶. This identity does not extend automatically to learned teacher heads, nonlinear maps or the separate feature-correction experiment.

## Data and interpretation

- The student uses the last token from blocks 14, 20, 25 and the normalized final output. The teacher always receives both questions. Ridge regularization is 0.5. All classifier fitting occurs offline. Each source has its own normalization and decision offset, so deployment requires a known source.
- There are 256 source QQP examples and 128 unlabeled adaptation pairs each from QQP, PAWS and Redis. Supervised variants use 20 overlapping draws of 32 source labels. The plain score projection uses no labels in the ridge fit. Pool balancing and earlier method selection used labels. Its repeated score columns are identical.
- The first sample has 640 pairs per source. The reserved sample has 800 per source, the next planned size after PAWS had too few eligible pairs for 1,024. Scored sources are class balanced. The code verified the previous confirmation digest and excluded normalized sentence components from earlier paired splits and across all new partitions. Near-duplicates and pretraining overlap remain possible.
- Each 95% interval uses 10,000 paired resamples of items within source and matched draws across sources. Intervals condition on fixed models, prompts, training pools and adaptation sets. Secondary intervals are unadjusted. No claim is made about unknown domains or an external leaderboard.

## Reproduce on Colab

Use an empty working directory on a Colab GPU. The evidence bundle records exact package versions in `results/v3/runtime.json`. Input and model revisions are pinned in the preparation scripts. Keep Python assertions enabled. Run from the repository root with the files from this commit.

```bash
set -eu
work=$(mktemp -d /content/deltakd.XXXXXX)
cp scripts/selective/{items,preload}.py "$work/"
cp scripts/paired_v2/{exclude,fresh,confirmation,capture,features}.py "$work/"
cp scripts/paired_v3/*.py scripts/paired_v3/*.md "$work/"
cd "$work"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python preload.py
python items.py
python exclude.py
python fresh.py
python cohort.py
python capture.py student source adapt blind
python capture.py teacher source adapt blind
python fit3.py
python predict.py
python evaluate.py
python caches.py
python reserve.py
python capture.py student reserved
python capture.py teacher reserved
python validate.py
python identity.py
python reserve_pack.py
python benchmark.py
python audit.py
python replay.py
python chart.py
python pack.py
```

For inference alone, use `student.py`, `items.py`, `preload.py`, `capture.py` and the saved `projection.npz` with the student snapshot in the Colab cache. Only the small model is loaded. Choose `qqp` for questions, or the matching `paws` or `redis` configuration for sentence pairs.

```bash
python -c "from huggingface_hub import snapshot_download; from preload import REVISIONS; n,r=REVISIONS['student']; snapshot_download(n,revision=r,allow_patterns=['*.json','*.txt','*.safetensors','*.jinja'])"
python student.py --source qqp "How long do bees live?" "What is the lifespan of a bee?"
```

## Saved evidence

The private `artifacts/paired_v3/` directory holds the chart, exported projections, two accuracy and comparison tables, four raw feature archives, the evidence archive and the inventory of Colab digests. Rates in CSV files are fractions. Extract all five archives together on Colab for a replay from the exact source files. The evidence includes the predictions, draws, fit and evaluation locks, runtime, prompts, labels, and per-pass timing data. The audit checked 316 summary rows and 6,320 draw rows. Keep dataset-derived records private.

Related work includes [RAIL-KD](https://aclanthology.org/2022.findings-naacl.103/), [target-like data for distillation](https://aclanthology.org/2024.findings-acl.132/) and [pattern-exploiting training](https://aclanthology.org/2021.eacl-main.20/). The architecture, data protocol and measurements above are specific to DeltaKD.
