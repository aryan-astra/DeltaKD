# DeltaKD paired-instruction follow-up

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

## What improved

For sentiment, keep the difference between the last-layer states for opposite questions. For question and sentence pairs, average the two prompt states within each of four layers, then concatenate the four averages. Learn a linear map from the smaller model's features to the larger model's features on training data. Fit a classifier in the predicted feature space. Fold both operations into one small set of weights per task. The application must supply the task, and each decision requires two prompts.

The previous method and the new rule used the same frozen Qwen3-0.6B student, Qwen3-1.7B teacher, training examples, labels, prompts and scored examples. The larger model is unnecessary at inference. Only the classification weights were trained. These results cover binary decisions on short English inputs. They do not measure free-form generation or constitute an official external leaderboard submission.

### Confirmation on a separate sample

The fixed rule in [CONFIRM.md](CONFIRM.md) improved mean accuracy by **2.93 percentage points** over the prior final-layer rule. The paired 95% interval was **+0.30 to +5.56** points. All 20 draws improved. Calculate differences before rounding the percentages.

| Source | Previous alignment | Task-specific alignment | Matched score transfer | Direct teacher |
|---|---:|---:|---:|---:|
| Amazon | 89.09% | 89.09% | 89.06% | 89.06% |
| Yelp | 92.28% | 92.28% | 92.19% | 94.69% |
| DynaSent R1 | 83.27% | 83.27% | 83.12% | 84.69% |
| Quora question pairs | 55.37% | 71.09% | 55.62% | 64.38% |
| PAWS | 49.95% | 51.06% | 53.44% | 71.88% |
| Redis | 50.23% | 51.02% | 64.38% | 88.75% |
| **All 1,920** | **70.03%** | **72.97%** | **72.97%** | **82.24%** |

The direct student scored 69.95%. Direct comparisons use the difference between the two Yes/No logit margins with a training-mean offset. The matched score transfer uses the same student layers as the feature method and learns to reproduce the teacher's answer margins. The two methods tied overall, with a paired difference interval of −2.22 to +2.19 points. The feature method has **no demonstrated overall advantage** over this simpler alternative. A tie in observed accuracy does not establish equivalence.

The main improvement came from Quora. Its question-ranking AUC also rose from 0.622 to 0.804, so a shift in the cutoff alone cannot explain the change versus the old student. The task-specific classifier predicted “same” for about 5% of PAWS pairs and 4% of Redis pairs. The datasets were balanced. Accuracy there remained near chance. Source-wise results are exploratory and intervals are unadjusted.

### Calibration with additional examples

The separate calibration experiment gave every method the same 128 examples from each source. Fitting the cutoff and scale did not use their answers. We excluded neutral examples at sampling. This assumes a known source and a usable reference batch. It can fail under shifts in the proportion of positive examples.

| Student or teacher | Confirmation accuracy |
|---|---:|
| Previous alignment, centered | 73.63% |
| Task-specific alignment, centered | 75.78% |
| Matched score transfer, centered | 76.93% |
| Task-specific alignment averaged with direct student scores | **77.44%** |
| Matched score transfer averaged with direct student scores | **77.55%** |
| Teacher, centered | 83.13% |

The blends average two standardized scores. The feature blend improved over the centered previous method by 3.81 points, with an interval of +2.38 to +5.28. Its difference from the score blend was −0.11 points, with an interval of −1.22 to +1.02. On Quora, centering alone gave the aligned student 72.39% and the teacher 70.31%. Their difference interval ran from −4.20 to +8.50 points. The student's lead over the teacher depends on where we set the cutoff.

### Why there are two rounds

1. [PLAN.md](PLAN.md) defined a single global choice. Selection used a 128-example development split. Four-layer means won. On the first 1,920 items this scored 68.33% versus 68.22% for the previous method. The interval covered zero. Sentiment dropped from 84.97% to 79.70%, while the pair tasks rose from 51.46% to 56.95%.
2. We inspected the first sample, including exploratory centering and mixing in `explore.py`. We then specified the task rule and secondary calibration comparisons before scoring a separate 1,920 examples. The fitted weights stayed unchanged. The two rounds share sources and training pools. DynaSent switched from R2 to R1 because there were too few unused R2 rows. Do not combine the rounds, compare their raw totals as a gain, or compare against percentages from the earlier 3,072-item study as if they used the same test.
3. Each source contributed 160 examples of each class in each round. The 768 calibration examples were additional. We excluded normalized component duplicates across the new rounds and the reconstructed earlier paired splits. This check cannot rule out near-duplicates or pretraining overlap.
4. The training pool contained 256 SST-2 and 256 QQP examples. Each of 20 overlapping random draws used 32 labels per task for the supervised head. Pool balancing and model selection also used labels. These are repeated draws from common pools, not independent full training runs. The score-only projection requires no labels in its regression. Paired intervals use 10,000 resamples of items within each source and draws within each task, conditional on the fixed development and calibration sets. No cross-source or cross-model generalization claim follows.

## Reproduce on a fresh Colab GPU

Use the repository snapshot containing these scripts. The private evidence archive also includes the scripts used on Colab. The observed environment used Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1, NumPy 2.4.6, SciPy 1.16.3, PyArrow 23.0.1, Matplotlib 3.10.0, Hugging Face Hub 1.33.0 and PEFT 0.22.0. Source revisions are pinned in the preparation scripts. Keep assertions enabled. Use an empty output directory for a new run. The scripts protect previous results by opening key files in exclusive mode.

Run this shell cell from the repository root in Colab.

```bash
set -eu
work=$(mktemp -d /content/deltakd.XXXXXX)
cp scripts/paired_v2/*.py scripts/paired_v2/*.md "$work/"
cp scripts/selective/items.py scripts/selective/preload.py "$work/"
cd "$work"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python preload.py
python items.py
python exclude.py
python fresh.py
python capture.py student train dev holdout
python capture.py teacher train dev holdout
python train.py
python grade.py
python explore.py
python confirmation.py
python capture.py student confirm
python capture.py teacher confirm
python second.py
python demo.py --export
python calibrated.py --export
python rank.py
python plot.py
python verify.py
python pack.py
```

The original Colab run cached the same revisions using the archived `models.py` helper. An exact replay of recorded outputs uses the source files in `evidence.zip` because the lock records byte hashes, including line endings. Numerical variation between GPU batches can change near-boundary predictions. For an audit without training or model downloads, extract all seven archives together in a fresh directory on Colab. Invoke `from verify import audit_inputs, audit_metrics` followed by `audit_inputs()`, `audit_metrics(False)` and `audit_metrics(True)` from Python there.

### Run only the exported student

Put the saved `student.npz` and `calibrated.npz` next to the scripts and use the pinned student snapshot. In a fresh Colab environment with the scripts, run these commands to download the student and try the two exports.

```bash
python -c "from huggingface_hub import snapshot_download as fetch; from preload import REVISIONS; name,rev=REVISIONS['student']; fetch(name,revision=rev,allow_patterns=['*.json','*.txt','*.safetensors','*.jinja'])"
python demo.py --review "The story was beautifully written."
python demo.py --questions "How long do bees live?" "What is the lifespan of a bee?"
python calibrated.py --source qqp "How long do bees live?" "What is the lifespan of a bee?"
```

The fixed export is 20,988 bytes. The 43,248-byte calibrated bundle includes both methods and six sets of reference statistics. Both require Qwen3-0.6B. Each exports draw zero, without choosing the best draw. On the saved confirmation features the exported fixed rule scored 72.71%, the feature blend 77.34% and the score blend 77.55%. The export checks matched the original cached decisions. A separate fresh T4 run of the fixed export matched 191 of 192 cached decisions when the batch changed. The two timed passes took 2.75 and 2.64 seconds each, excluding model loading. Across four splits, capture took about 67 seconds for the student and 146 seconds for the teacher, with peak allocated GPU memory of 1,351 and 3,687 MiB respectively. This timing covers feature extraction only.

## Evidence and references

The private local bundle is in `artifacts/paired_v2/`. Open `results.png` for the summary, `accuracy.csv` for all method scores, and `comparisons.csv` for paired differences. The CSVs express rates as fractions. The six activation archives and `evidence.zip` preserve the prompts, source revisions, keys, raw states, fitted parameters, per-item scores, label draws, diagnostic runs, development results, confirmation and audit. The archive includes the initial export error log and the successful corrected run. The inventory stores sizes and SHA-256 digests calculated in Colab. Keep these data private and respect the original dataset licenses.

The alternatives and controls were informed by [Alpman and Altun's transfer study](https://arxiv.org/abs/2611.41870) and [reference implementation](https://github.com/RuneLabAI/linear-probe-transfer), and the calibration comparison by [Zhou et al.](https://arxiv.org/abs/2309.17249). The source mix includes [PAWS](https://github.com/google-research-datasets/paws) and [Redis synthetic pairs](https://huggingface.co/datasets/redis/llm-paraphrases). These are custom paired-prompt evaluations. The reported scores come from the saved DeltaKD runs.
