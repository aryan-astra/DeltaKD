# Reproducing DeltaKD

Run from a fresh clone. The pilot uses a **single GPU** sequentially. Training and scoring run in Colab. The local machine prepares the inputs, checks the returned files, computes statistics and renders the dashboard.

## 1 · Local preparation

Python 3.11 or later and [uv](https://docs.astral.sh/uv/) are required. These commands install only the local reporting dependencies. Keep Colab credentials in the official CLI's OS credential store. Never put them in a notebook or project file.

```sh
uv sync --frozen --extra report
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync python -m deltakd.copa --output artifacts/data/copa.jsonl
uv run --no-sync python -m deltakd.multiwoz --split validation --limit 128 --output artifacts/data/mw_validation.jsonl
uv run --no-sync python -m deltakd.multiwoz --split test --limit 128 --output artifacts/data/mw.jsonl
uv run --no-sync python -m deltakd.prepare
```

The loaders verify the original archive checksums. Keep the data local and follow the terms of the source datasets. See the [protocol](PROTOCOL.md) for the split digests. The data generator refuses to overwrite different combined inputs.

## 2 · Connect a GPU

Install the [official Colab CLI](https://github.com/googlecolab/google-colab-cli) and follow its sign-in instructions. Google lists Linux and macOS as supported platforms. The pilot also ran on Windows with Python 3.13 and CLI 0.8.1. A free T4 depends on quota and availability.

```sh
uv tool install google-colab-cli==0.8.1
colab sessions
colab new -s deltakd-pilot --gpu T4
colab status -s deltakd-pilot
```

Use an unused session name. Never stop unrelated runtimes to make room. The stock pilot image provided Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1, PEFT 0.22.0, Accelerate 1.16.0 and psutil 5.9.5. Check the actual image before any installation. The `gpu` extra describes the library versions for a separate compatible environment. It is unnecessary for the local transport.

## 3 · Prepare the teacher and train the students

Run these commands in order. Every name identifies a separate, immutable output. These commands reproduce the corrected pilot. The discarded first shuffled run is intentionally omitted. The first run stores teacher features and scores in the session cache. The other methods reuse the same training split. Each run emits telemetry and downloads a verified results archive. Check validation results with the reporting commands below.

```sh
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name v2_teacher --data artifacts/data/development.jsonl -- --method teacher
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name v2_base --data artifacts/data/development.jsonl -- --method base
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name v2_sft --data artifacts/data/development.jsonl -- --method sft
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name delta42 --data artifacts/data/development.jsonl -- --method delta
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name controls --data artifacts/data/development.jsonl -- --train-suite labels distances features soft
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name rep17 --data artifacts/data/development.jsonl -- --train-suite sft delta --seed 17
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name rep73 --data artifacts/data/development.jsonl -- --train-suite sft delta --seed 73
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name focus --data artifacts/data/development.jsonl -- --train-suite worst focused
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name shuffle42 --data artifacts/data/development.jsonl -- --method shuffled
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name check17 --data artifacts/data/development.jsonl -- --train-suite shuffled distances --seed 17
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name check73 --data artifacts/data/development.jsonl -- --train-suite shuffled distances --seed 73
```

Model revisions are pinned in [experiment.py](deltakd/experiment.py). Downloads use the public model hub. The teacher cache includes the original training-data digest, revision and layer. Mixing different versions raises an error. The runner trains a fresh adapter for each method. A suite is transferred to the local machine after all its methods finish.

## 4 · Evaluate the frozen models

First lock the 19 model configurations and verify the training order and input digests. This step uses a different data file with no training rows. The evaluation suite opens each run's metadata, restores the corresponding adapter where applicable and saves its digest. The public COPA validation split is reserved for this stage.

```sh
uv run --no-sync python -m deltakd.freeze
uv run --no-sync python scripts/colab.py --session deltakd-pilot --name final --data artifacts/data/evaluation.jsonl -- --evaluate v2_teacher v2_base v2_sft delta42 shuffle42 controls/labels controls/distances controls/features controls/soft rep17/sft rep17/delta rep73/sft rep73/delta focus/worst focus/focused check17/shuffled check17/distances check73/shuffled check73/distances
```

## 5 · Verify, visualize and release the GPU

```sh
uv run --no-sync python -m deltakd.freeze --verify-final
uv run --no-sync python -m deltakd.audit --input artifacts/results --data artifacts/data --output artifacts/report/audit.json
uv run --no-sync python -m deltakd.report --input artifacts/results --output artifacts/report
uv run --no-sync python -m deltakd.curves --input artifacts/results --output artifacts/report
uv run --no-sync python -m deltakd.signals --input artifacts/results/v2_teacher/signals.jsonl --output artifacts/report
uv run --no-sync python -m deltakd.primary
uv run --no-sync python -m deltakd.contrast
uv run --no-sync python scripts/office.py --export artifacts/DeltaKD.html
colab stop -s deltakd-pilot
```

The audit checks input identity, prediction coverage, probabilities, argmax decisions, quartet membership, signal scaling and optimizer logs. The primary comparison requires all three seed pairs. The other reports can also run on partial results. Stop the GPU after confirming that the expected archives and adapters are local.

## Live office

Run `uv run --no-sync python scripts/office.py` in a separate terminal. Open [the local dashboard](http://127.0.0.1:8765/) and select a desk. Stop the dashboard with Ctrl+C. The server binds only to the loopback interface and serves the single-page UI and a filtered status feed.

| Local path under `artifacts/` | Contents |
| --- | --- |
| `data/` | Verified source data and the combined input files |
| `transport/` | Local transfer receipts, redacted command logs and downloaded ZIPs |
| `results/` | Per-question answers, probabilities, raw logits, step traces, checkpoints and environment manifests |
| `office/telemetry.jsonl` | GPU utilization, GPU memory, CPU and RAM sampled during runs |
| `office/agents.json` | Optional manually maintained list with id, name, role, task and status for each desk |
| `office/events.jsonl` | Optional research log with ISO timestamps in `time` and short descriptions in `text` |
| `report/` | Tables, uncertainty estimates and PNG and SVG figures |

Desk states are a project log. They are maintained separately from sampled Colab hardware readings. The dashboard refreshes every four seconds and marks stale readings. Scores appear once a verified local result is available. The replay slider covers the latest 160 samples in the live feed and every recorded sample in an HTML export. The recording contains sampled measurements, with no interpolation over gaps.

## Recovery

If the CLI loses its connection before a heartbeat, the driver allows two retries. If the job finished on the remote side but the download failed, reuse its receipt with `uv run --no-sync python scripts/colab.py --session deltakd-pilot --name RUN_NAME --fetch-only`. A successful recovery requires the original remote ZIP and completion record. An interrupted training run has no mid-epoch resume. Use a new run name for a new attempt and retain the failed log. An expired Colab session loses remote-only files.

## Exploratory follow-up on matched wordings

This check was added after the original results revealed a reversal between template families. It uses the six frozen answer-only and DeltaKD adapters. It leaves the original evaluation untouched. A new set of 80 schedules is balanced across all eight ways of positioning original values in the A/B alternatives. For each schedule, both the rule and request are rephrased together. The two variants share all facts, options and targets.

The input checksum is `94f6c83a5a1dbff969ff869b4c2ed4f9aba9de58efa95b3bc42bf85656b4fa2f`. Generate it once. The restore command checks the files against the local frozen inventory and transfers the adapters and manifests to a fresh session. Use an available session name and free accelerator. No training occurs here.

```sh
uv run --no-sync python -m deltakd.paired_prompts
colab new -s deltakd-paired --gpu T4
uv run --no-sync python -m deltakd.restore --session deltakd-paired
uv run --no-sync python scripts/colab.py --paired --session deltakd-paired --name wording --data artifacts/paired/input.jsonl -- --evaluate v2_sft delta42 rep17/sft rep17/delta rep73/sft rep73/delta
uv run --no-sync python -m deltakd.paired_report
colab stop -s deltakd-paired
```

Inspect `artifacts/paired/report/report.md` and its CSV files. Compare both methods on each wording, strict success across both, and the share of answers that flip. The two-pass experiment averages candidate logits across paraphrases before selecting A or B. It doubles the query count. The gap between methods on wording 1 minus the gap on wording 0 measures how strongly the comparison depends on phrasing. Uncertainty covers the 80 schedules conditional on these particular templates and training seeds.
