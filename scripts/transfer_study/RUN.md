# Reproduce the transfer study on Google Colab

For inference, see [the paraphrase demo](INFERENCE.md) or [the choice demo](CHOICE_DEMO.md). For a CPU-only statistical check on Colab use the much smaller [outcome bundle](RECHECK.md). The full rebuild below is for a project workspace that has the earlier private archives. A public checkout does not contain those archives.

For the finished experiment, use [the recovery procedure](confirmation/RUN.md). It can restore the measured predictions, labels and code and check them without loading an LLM. A new end-to-end run on another system can produce different numerical results, metadata and file hashes. Several scripts explicitly validate the archived experiment. Keep the original evidence and all its guards intact.

## Inputs

Work on one Colab GPU. Our research run used a Tesla T4. Avoid concurrent benchmarks. The raw inference timings were captured before starting the competing study jobs. The later job logs include I/O, scheduling and some overlapping GPU use. They do not provide independent hardware comparisons.

The recorded runtime used Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 5.24.1, Accelerate 1.16.0, huggingface_hub 1.33.0, safetensors 0.8.0, tokenizers 0.23.3, peft 0.22.0, numpy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, PyArrow 23.0.1, Matplotlib 3.10.0, requests 2.34.2 and nbformat 5.11.1. Exact prefixes and digests may depend on device, kernels, library versions, line endings, and floating-point precision. The pipeline stops if it cannot validate prerequisites. Use the recorded caches to inspect a run on a different environment.

Upload these files to the parent of a new, empty working directory. Their digests are checked. Retain the existing local copies.

| Project file below artifacts/ | Colab name |
| --- | --- |
| final_run/evidence.zip | final_evidence.zip |
| final_run/student_eval.zip | student_eval.zip |
| final_run/teacher_states.zip | teacher_states.zip |
| paired_v3/evidence.zip | previous.zip |
| signal/evidence.zip | science_history.zip |

Use Bash in the Colab runtime. Stage a copy of this directory as /content/transfer_study with LF endings. Set up the older release **first** because it includes an earlier INFERENCE.md. The old code supplies pinned tokenization, training templates, the original adapter and the examples to exclude. The newly captured student caches must agree with the original training release before replication begins.

```bash
set -eu
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir /content/dk
cd /content/dk
cp ../transfer_study/restore_study.py .
python restore_study.py final_evidence.zip previous.zip student_eval.zip teacher_states.zip
cp -r ../transfer_study/. .
cp delta.py package/delta.py
python preload.py
python extra_models.py
python reprime.py
for seed in 491031 491032 491033 491034; do python replicate.py "$seed"; done
python tables_study.py
python components.py
python cohort_study.py
```

The original seed is 281994. Training uses 409,600 parameters in rank-8 query and value updates in the last ten transformer blocks. The two epochs use opposite presentation orders, 32 pairs per batch and 144 updates per epoch. The score target mixes 75% label and 25% teacher probability. Both feature arms use an additional 0.10-weighted relation loss. The shuffle keeps source and label fixed. The first release's adapter shuffle differs from the score-preserving controls on the linear student.

## Development archive and preselected fits

The following screen reconstructs the development evidence. The frozen settings in the code are used even if numerical differences on another runtime change an ordering.

```bash
python nli.py train dev
python large.py large train dev --batch 32
python dev_ridge.py
python verify_transfer.py
python gold_search.py
for d in 0.005 0.05 0.5 5; do python pilot.py teacher 20 "$d"; done
for layers in 14 28; do python pilot.py teacher "$layers" 0.5; done
python pilot.py large 20 0.05
for d in 0.005 0.05; do python score_basis.py teacher 20 "$d"; done
python score_basis.py large 20 0.05
python few.py
python full.py
python build_package.py
python panel_cache.py panel inverted
python score_study.py linear
CUDA_VISIBLE_DEVICES= python preflight.py
python speed.py
python latency_summary.py
```

## Blind predictions and checks

```bash
python nli.py panel
python large.py teacher panel --batch 48
python replay_adapters.py
python verify_package.py delta20 ordered25
python one_by_one.py
python large.py large panel --batch 32
python score_study.py refs
python factor_capture.py
CUDA_VISIBLE_DEVICES= python factor_fit.py
python random_labels.py
CUDA_VISIBLE_DEVICES= python projected_geometry.py
CUDA_VISIBLE_DEVICES= python rotation_test.py
CUDA_VISIBLE_DEVICES= python rotate_control.py
CUDA_VISIBLE_DEVICES= python outer_test.py
CUDA_VISIBLE_DEVICES= python verify_check.py
python demo_bundle.py bundle
python demo_bundle.py check
```

The 4B checkpoint uses its own assistant cue. This does not alter user instructions. The data check compares all token prefixes, allowing the verified four-token suffix in the two smaller models.

## Independent choice branch

```bash
mkdir -p mc/{cache,weights,scores,summary}
python -m choice.data
python -m choice.cache student
python -m choice.cache teacher
CUDA_VISIBLE_DEVICES= python -m choice.preflight
python -m choice.fit
CUDA_VISIBLE_DEVICES= python -m choice.seal
CUDA_VISIBLE_DEVICES= python -m choice.evaluate
CUDA_VISIBLE_DEVICES= python audit_choices.py
CUDA_VISIBLE_DEVICES= python choice_analysis.py
python export_choices.py bundle
python export_choices.py trial
python choice_charts.py
```

The choice manifest is independent. It must precede grading. The auxiliary single-request check and projected rotations were specified while the paraphrase results were still closed. The calibration diagnostic and visualization are descriptive. The two studies do not share a leaderboard.

## One grading pass

```bash
python -u evaluate_all.py
python -m figures.primary_charts
python -m figures.model_charts
python -m figures.training_charts
```

The first command runs supplemental_lock.py and registry.py before any main score calculation. The lock binds every score, readout, training selection and analysis script. It also includes unrelated earlier utility scripts in the working directory. Use a fresh directory for an independent run. Do not replace an existing predictions.json. Keep prediction code and data sealed while grading. The remaining commands produce charts from the completed tables.

## Context and timing

The following is the run sequence for the original locked workspace. Skip these commands on a restored copy with completed results. The matched teacher calibration script checks the precise SHA-256 of the original manifest. Use the reference workspace from [recovery](confirmation/RUN.md) to inspect those inputs. The reference timings load pinned models, so use an otherwise idle GPU and the recorded model cache. Each command runs independently and writes its own result.

```bash
python -m figures.resources
CUDA_VISIBLE_DEVICES= python -m figures.context_fit
python -m figures.context_grade
python -m figures.context_charts
for role in teacher nli large
do
    python -m figures.reference_speed "$role"
done
python -m figures.time_summary
python -m figures.time_charts
```

The [follow-up plan](figures/CONTEXT.md) distinguishes label-matched references and controlled warm inference timings. The main result includes both the stronger and weaker comparisons. The additional [fresh-panel procedure](confirmation/RUN.md) has an independent draw, prediction lock, statistical replay and evidence collection.

Internal transport scripts create verified private ZIPs throughout a run. They are unnecessary for scoring. The archival commands in collect_study.py depend on the stage-specific ZIPs created during the original execution. They are not a substitute for those files. Temporary prefix arrays can be rebuilt and are omitted from the local delivery. Prior study evidence, model caches and the downloaded data remain private. Running the evaluation locally on a personal computer is unnecessary.
