# DeltaKD · Final controlled run

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

The development-selected research model is **Qwen3-0.6B with feature-aligned LoRA adapters**. It got 1,770 of 2,400 main-test decisions correct (73.75%). The earlier one-prompt student got 1,630 correct (67.92%) on these exact pairs. The new model used a larger labeled training pool. The improvement over that earlier student cannot isolate the effect of alignment.

The best observed main-test accuracy came from **a supervised linear classifier on frozen Qwen3-0.6B states**. That method used no teacher. It answered 1,813 correctly (75.54%). It remains a comparison model because the [selection rule](PLAN.md) chose among the three genuine adapter runs on development data. Both are in the inference download.

## What the experiment answered

| Comparison on the same 2,400 examples | Difference in points | Paired 95% interval |
|---|---:|---:|
| Feature adapter minus previous student | +5.83 | +3.92 to +7.79 |
| Feature adapter minus teacher-score adapter, primary | +0.71 | −0.13 to +1.54 |
| Feature adapter minus shuffled-feature adapter | +0.46 | −0.21 to +1.13 |
| Feature adapter minus label-only adapter | +1.00 | +0.08 to +1.88 |
| Feature adapter minus direct teacher | −0.96 | −2.88 to +1.04 |
| Frozen label classifier minus direct teacher, exploratory | +0.83 | −1.13 to +2.83 |

On the primary comparison, feature alignment corrected 60 errors and introduced 43. Its net gain was 17 answers. Both the score-only and shuffled-control intervals include zero. **The evidence does not establish that correctly paired teacher features caused the improvement.** The frozen label classifier's 20-answer lead over the teacher also remains uncertain. Its comparisons in `exploratory.csv` were added after seeing the locked scores, using existing decisions with no refit.

### Accuracy by source

| Method | Main test | Quora | PAWS | Redis | PARADE, external |
|---|---:|---:|---:|---:|---:|
| Direct teacher, Qwen3-1.7B | 74.71% | 67.50% | 70.88% | 85.75% | 57.23% |
| Direct student, Qwen3-0.6B | 61.17% | 60.50% | 57.50% | 65.50% | 53.02% |
| Previous one-prompt projection | 67.92% | 64.12% | 63.75% | 75.88% | 62.17% |
| Frozen classifier, gold labels | **75.54%** | 77.75% | 73.38% | 75.50% | 61.43% |
| Frozen classifier, teacher scores | 70.04% | 67.62% | 67.38% | 75.12% | 55.83% |
| LoRA, gold labels | 72.75% | 74.00% | 68.50% | 75.75% | 64.53% |
| LoRA, labels and teacher scores | 73.04% | 74.62% | 68.25% | 76.25% | 64.01% |
| **LoRA, labels, scores and features** | **73.75%** | **75.12%** | **69.38%** | **76.75%** | **64.16%** |
| LoRA, shuffled teacher features | 73.29% | 74.75% | 69.12% | 76.00% | 63.64% |
| Exported feature adapter, full replay | 73.71% | 75.00% | 69.38% | 76.75% | 64.01% |

The feature adapter outscored the teacher on Quora by 7.625 points and on PARADE by 6.93. It trailed by 1.50 points on PAWS and 9.00 on Redis. These are exploratory, source-specific comparisons. The label-only adapter had the highest PARADE point estimate. Separating this test matters because it covers definitions of computer science concepts rather than the training domains. No official TinkerBench or open-ended generation result is claimed. The earlier 70.79% used different pairs.

## Implementation and evaluation

- **Inputs.** The main test contains 800 balanced pairs from each of QQP validation, PAWS-Wiki test and Redis synthetic test. The separate PARADE test retains 1,356 of 1,357 pairs under the input filters, with 118 concept clusters. No adaptation uses its examples. The training splits contributed 1,536 labeled examples and 256 development examples per main source. Redis training sampled from the first shard. Normalization removed punctuation and folded case before excluding components seen in 25,823 historical normalized strings and across new splits. Repeated components within PARADE can remain. The audit checks exact normalized overlap, not paraphrased near-duplicates, common source families or pretraining exposure.
- **Model.** The larger model sees the two complementary instructions. Each student decision uses one positive instruction. Training changes 409,600 parameters through rank-8 updates to query and value matrices in blocks 19–28. Lower blocks and the fixed Yes-minus-No readout remain frozen. All variants use the same two epochs, first original then reversed input order. Each uses batches of 32, AdamW up to 0.0002, 5% warmup, linear decay, dropout 0.05, norm clipping at 1 and seed 281994.
- **Loss.** The binary student logit is half the Yes-minus-No margin. For the score and feature arms, blend 75% gold target with 25% sigmoid of the training-source-standardized teacher difference multiplied by 1.5. The feature arm adds 0.10 times one minus the similarity between two normalized Gram matrices. Student vectors come from the final normalized state. Teacher vectors average both block-25 states and are centered within training source. Each batch is centered, each row normalized, self-similarity removed, and the flattened matrices compared by cosine. A matched control permutes teacher vectors within source and label while preserving the score targets.
- **Baselines.** The frozen classifiers fit ridge heads with penalty 0.5 on the same 4,608 training pairs, using layers 14, 20, 25 and 28. They use source-specific training normalization. The old classifier uses the earlier exported projection. The direct models use mean-centered training margins. On PARADE the new comparison methods use pooled statistics and the old projection averages its three existing heads. These methods differ in supervision, readout and calibration.
- **Selection.** All second epochs won on development accuracy. Labels scored 72.66%, scores 73.18%, features 74.61%, and the excluded negative control 73.70%. No model selection used test accuracy. The test keys were separated during dataset creation, and file checksums and prediction scores were locked before grading. The bootstrap uses 10,000 paired resamples within source and class on the main sample, or whole concepts for PARADE. Intervals are unadjusted and conditional on one training seed and fixed choices. They do not capture training-seed or model-family variation.
- **Compute.** One Colab Tesla T4, FP16 backbone and FP32 trainable weights. The four adapter runs used 1,152 updates in total, about 248 seconds of training including development scoring, with a peak of about 5,264 MiB allocated by PyTorch. Teacher feature extraction took about 266 seconds and student caching about 97 seconds. These times exclude model downloads and setup. The backbone is still required at inference.
- **Checks.** A temporary NumPy cache header used a NumPy integer representation that the reader rejected before fitting. We fixed the writer and repaired those headers in Colab, verifying unchanged body digests. The evidence archive preserves that repair and the initial failed startup log. Prefix replay and original outputs had 0.999989 correlation before training. The winning adapter was loaded into the full model and run on all 3,756 test pairs. One main and two external decisions changed. Use the full replay row when describing the exported artifact. The two compact frozen heads reproduced cached scores to below 1e−8 absolute error. We smoke-tested both commands after extracting the student bundle. The independent audit verified 37,560 decisions, 50 metric rows, 70 comparisons, training steps, hashes and split separation.

## Files and replay

The private local directory `artifacts/final_run/` contains `DeltaKD_student.zip` with inference code and the small trained weights, `comparison.png`, `classification.csv`, `contrasts.csv`, `exploratory.csv`, `audit.json`, `verdict.json` and the export smoke log. [Inference instructions](INFERENCE.md) explain the GPU setup and how to load the adapter or the frozen heads. See the [research notes](RESEARCH.md) for related papers, code and community leads.

The four evidence archives are `evidence.zip`, `teacher_states.zip`, `student_fit.zip` and `student_eval.zip`. Extract together on Colab. They preserve input texts, output keys, scores, raw task features, training traces, every epoch checkpoint and script. Do not publish the private evidence or redistribute dataset text without checking the source licenses. The large temporary per-token prefix arrays are reproducible scratch files. The smaller last-token feature records are archived. `inventory.json` contains Colab sizes and digests for the primary exports. The exploratory comparison and smoke log were saved afterward.

For a clean replay, copy the previous v3 evidence archive to `/content/previous.zip` and its projection to `/content/projection.npz`. Use the package versions in the bundle's `runtime.json` on a compatible Colab GPU. Run this bash cell from the repository root. Leave assertions enabled.

```bash
set -eu
work=$(mktemp -d /content/dk-final.XXXXXX)
cp scripts/selective/{items,preload}.py scripts/paired_v2/capture.py "$work/"
cp scripts/final_run/*.py scripts/final_run/*.md /content/projection.npz "$work/"
cd "$work"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
python preload.py
python fetch.py
python sample.py
python teacher.py
python prefix.py
python train.py
python archive.py
python predict.py
python check.py
python grade.py
python audit.py
python readouts.py --export
python plot.py
python pack.py
python exploratory.py
```

Use an empty directory for a full rerun. The corrected writer needs no cache repair. Locked file hashes in the original evidence apply to the archived bytes. Floating-point differences across runtimes and batch shapes can change decisions near zero.
