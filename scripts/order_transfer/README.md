# Reproduce the DeltaKD answer-order tests

Use a Google Colab GPU and a new directory. Copy the files in this directory into it with LF line endings. Run the commands below in that directory. The working directory holds `artifacts/signal`. Use a separate working directory for each run. Source versions and dataset revisions are pinned in the scripts. The recorded T4 used Python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1, huggingface_hub 1.33.0, numpy 2.4.6, pyarrow 23.0.1 and matplotlib 3.10.0.

## Run the saved small model

Copy `student.npz` and `student.json` into `artifacts/signal`. These hold a 1,345-weight readout, four offsets and provenance. The base model is required. Put a JSON array in `questions.json` with one string `question` and a list `options` of four different strings per item. Omit labels. The command writes answers and scores to `artifacts/signal/demo_new_answers.json`. Choose a different demo name for each run.

```bash
python - <<'PY'
from capture import REVISIONS
from huggingface_hub import snapshot_download
name, rev = REVISIONS['student']
snapshot_download(name, revision=rev, allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
PY
python student.py predict --input questions.json --name demo_new
```

The saved head uses the first training seed, 17. The study reports the mean of individual runs over five subsets. The head makes one pass for a science question. It does not include the separate task-specific calibration diagnostic. Near ties can flip across half-precision batches. The export contains no Qwen base weights.

## Run the experiments from scratch

Use a fresh directory without the exported results. The first block includes the primary study in [PLAN.md](PLAN.md). The adaptive policy is a separate experiment.

```bash
set -e
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python - <<'PY'
from capture import REVISIONS
from huggingface_hub import snapshot_download
for name, rev in REVISIONS.values():
    snapshot_download(name, revision=rev, allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
PY
python test_transfer.py
python data.py
python capture.py student train validation
python capture.py teacher train
python freeze.py
python adaptive.py tune
python capture.py student test
python grade.py
python adaptive.py evaluate
python smoke.py
python replica.py
python capture.py student replica
python replica_grade.py
python live.py
python scarce.py
python verify.py
```

The next block reproduces the exploratory comparisons. Keep the fitted weights fixed before reading HellaSwag scores.

```bash
set -e
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python story.py
python -c 'import matched; matched.fit()'
python matched_grade.py
python calibration.py
python student.py check
python student.py predict --input artifacts/signal/example_inputs.json
python check_student.py
python batch_check.py
python plot.py
```

`student.py fit` alone rebuilds the student export from the training prompts and student cache with the selected settings. It ignores answer keys. Run it in place of `student.py check` if the teacher and comparison archives are unavailable. Model selection used 858 labeled ARC validation questions. The experiment leaves both language models frozen.

## Read the outputs

- `scores.csv`, `contrasts.csv` and `decisions.json` contain the 3,347-example experiment. `arc` is the primary test. The pooled science set also contains OpenBookQA and SciQ. The full results include the stronger four-call average.
- `matched_summary.csv` and `matched_ci.csv` compare training targets under the same 512-question budget. Use `best` for the validation-selected settings and `standard` for sensitivity to regularizing every coefficient. `test`, `replica` and `story` refer to the science, ten-subject MMLU and single-source-per-example HellaSwag subsets.
- `calibration.csv` and `calibration_ci.csv` test whether letter preferences explain the gains. Methods ending in `_target` use unlabeled examples from other folds of the evaluation task. This requires access to the target distribution. `affine_target` uses a full four-score linear correction with offsets. `self_target` recenters the independently fitted readout. Their intervals hold calibration and training samples fixed.
- Scores are fractions. Accuracy averages four single-order predictions per question. Robustness requires a correct choice under all four cyclic orders. The intervals resample questions 10,000 times and omit adjustment for exploratory comparisons. Scores on these filtered, reordered subsets do not represent leaderboard submissions.
- `independent_fit.json`, `checked.json`, `demo_drift.json` and `timings.csv` record consistency checks, live prediction differences and timing. `stopping.csv` measures replay. Only the timed 512-question subset measures actual adaptive runtime.
- Keep the local data archives private. Extract `evidence.zip`, `predictions.zip` and `controls.zip` together in a clean Colab directory to restore the scripts, source snapshots, predictions and metadata. Concatenate each set of matching `.npz.part*` files in numeric order under `artifacts/signal` and verify against `pieces.json`. The scripts intentionally refuse to overwrite existing results.
