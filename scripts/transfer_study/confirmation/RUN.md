# Use the archived experiments on Google Colab

## Quick checks

Start a fresh Colab session for each notebook. All private study files referred to below are in `artifacts/transfer_study/confirmation/`. In Colab choose **File → Upload notebook**, then **Runtime → Run all**. The [aggregate results notebook](../../../docs/transfer/Results-DeltaKD.ipynb) is also in the repository. Keep the training representations, weights, raw examples, and private evidence bundles out of Git.

| Goal | Files to upload | Runtime and output |
| --- | --- | --- |
| Inspect the QQP improvement | [Verify-QQP.ipynb](../../../docs/transfer/Verify-QQP.ipynb) | CPU. Recount nonduplicates and real duplicates separately from 864 rows of embedded aggregate counts. |
| Compare results without running an LLM | Results-DeltaKD.ipynb | CPU. Embedded aggregate counts reconstruct 3,840 metric rows, including 960 rows averaging the budgets. Choose either pool, a label count, mean or first draw, and a reference. |
| Refit the classifier from saved features | Train-DeltaKD.ipynb and DeltaKD-Training.npz | CPU. Upload the 142,337,805-byte NPZ in the Files sidebar under /content first. Reconstruct aligned, score and adaptive classifiers with 192 labels. No question text or held-out key is included. |
| Enter a pair of texts | Compare-DeltaKD.ipynb | GPU. Downloads the pinned Qwen3-0.6B base once. Compares four readouts from each pool, embedded in the notebook. Use `other` for an unknown source. The sign gives the answer. A margin is not a probability. |
| Check the original 20 decisions | Check-Confirmation.zip | CPU. Follow [the independent check](CHECK.md). The program only requires NumPy and Python. |

The notebooks answer different questions. A strong average does not guarantee that the first chosen fit will attain that score. In the live notebook, read **DeltaKD-20** for our primary student. The default pool is `pool_1`. The teacher takes no part during live inference. The CPU training notebook begins after the teacher and student have produced their representations. Its run time excludes representation collection.

## Recover a complete private run without training

Use a new Colab session with several GB of free storage. Put the archived sources in the following layout. Use the original files from the same experiment. Recreated ZIPs have different digests. No Git credentials or paid services are needed.

- Put the study's primary `inventory.json`, ZIP files and DeltaKD20.ipynb in `/content/saved/`.
- Add the five **earlier** ZIP inputs under the Colab names in [the original input table](../RUN.md#inputs) to the same directory.
- Put the confirmation inventory and its listed ZIPs, training NPZ, notebooks and notebook check JSONs in `/content/saved/confirmation/`. Do not mix the two tables.zip files or the two inventories.
- Upload [restore.py](../lab/restore.py) as `/content/restore.py`. Use the current repository version when restoring. It preserves partial and final logs in separate paths. The historical source snapshots inside the archives precede this recovery fix. It uses only Python's standard library. The destination must be new. The script checks the pinned inventories before extraction and refuses unsafe paths, archive conflicts and mismatched locks.

In a Colab Bash cell, run the following from /content.

```bash
set -eu
python restore.py saved reviewed --confirmation-sha256 7871b1d1fc57cae87189cff128461fabf0e372abe70b75566742865d7ab798f8
cd reviewed
CUDA_VISIBLE_DEVICES= python -m confirmation.seal
```

This procedure restored 1,047 unique files and verified 701 distinct locked files on Colab. It leaves the original log snapshots intact and puts the confirmation logs under replication/logs/. The second command reconstructs the prediction manifest, compares it with the saved manifest and exits without changing that manifest. It needs the study libraries listed in [the full run guide](../RUN.md). The anonymous checks and notebooks in the table above are separate portable files and remain in the archive directory.

The study and confirmation prediction locks begin with `684f7fe1e03da96f` and `2e0ad686a807b868`. The second manifest also binds the first. Checksums detect a change relative to the archived release. They do not authenticate where the underlying examples came from or prove that no model saw any of them in pretraining.

## Reconstruct the confirmation from the initial study

This is the execution order for a **new** Colab session. Skip this section to inspect existing results. Use an empty workspace and keep both saved studies intact. A checkout alone lacks the private archives. The original experiment checks exact dependencies, prompts and byte sequences. Numerical results and new locks can differ with hardware or runtime versions.

1. Stage only the primary inventory and its inputs as above. Run `python restore.py saved trial` without the confirmation digest. Copy the two historical files `previous.zip` and `science_history.zip` and the other three earlier inputs beside the new directory in /content. Copy the repository's `confirmation/` and `lab/` folders into trial with LF line endings. Use the archive's original base files with their recorded bytes. You need the repository version of lab/restore.py only for the recovery step.
2. Cache the pinned Qwen revisions with `preload.py` on the Colab runtime. The captures require the cached checkpoint files on the runtime. The source audit needs the three original training tables. The code block below restores those separately without editing the archived release manifest. Do not regrade or replace the original trial's completed first panel. Work from the trial directory. Use a T4 or sufficient equivalent GPU.
3. Run the following as Bash cells. The sampling code reserves one fresh training pool, separates the fresh answer key, and records the inclusion counts. The student capture also saves reversed training inputs. The lock must precede grading. If interrupted, inspect the last complete stage instead of replacing an existing answer key or manifest.

```bash
set -eu
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
python preload.py
python - <<'PY'
from pathlib import Path
from fetch import fetch
from confirmation.common import read,digest

root=Path("tables")
root.mkdir(exist_ok=True)
info=read("blind/releases.json")
for dataset in ("qqp","paws","redis"):
    target=root/(dataset+"-train")
    path=fetch(dataset,"train")
    if not target.exists():
        target.symlink_to(path.resolve())
    assert digest(target)==info[target.name]["sha256"]
    print(dataset,"source table verified")
PY
python -m confirmation.test_reliability
python -m confirmation.test_grade
python -m confirmation.test_verify
python -m confirmation.draw
python -m confirmation.capture student pool_1
python -m confirmation.capture teacher pool_1
python -m confirmation.fit
python -m confirmation.compile
python -m confirmation.capture student held
python -m confirmation.score student
python -m confirmation.similarity
python -m confirmation.usage capture
python -m confirmation.capture teacher held
python -m confirmation.score teacher
python -m confirmation.seal
python -m confirmation.grade
CUDA_VISIBLE_DEVICES= python -m confirmation.audit
CUDA_VISIBLE_DEVICES= python -m confirmation.usage grade
python -m confirmation.check build
OPENBLAS_NUM_THREADS=2 python replication/verification/verify.py
python -m confirmation.check release
```

The data recipe and the decision criteria are in [PLAN.md](PLAN.md). The study has no rule for picking a favorable model after this point. Save failed comparisons too. The grading registry lists 15 distinct methods.

## Descriptive follow-ups and packaging

The following commands run on the same frozen workspace after grading. No additional language-model predictions enter the results. The demo check uses a GPU for new example sentences. The scripts below are outside the original lock and cannot change any primary decision. For interpretation read [the interval check](../lab/BANDS.md) and [the error breakdown](../lab/CLASSES.md).

```bash
python -m lab.test_bands
python -m lab.bands
CUDA_VISIBLE_DEVICES= python -m lab.classes
python -m lab.class_bands
python -m lab.confirm_charts
python -m lab.error_charts
CUDA_VISIBLE_DEVICES= python -m lab.build package notebook verify
python -m lab.compare bundle verify
CUDA_VISIBLE_DEVICES= python -m lab.review
python -m confirmation.archives training student teacher
python -m confirmation.archives outputs inventory
```

CSV files and machine-readable checks are under `replication/results/`. Each interval matrix has an explicit comparison number or column. The ZIP inventories record member counts, byte counts and SHA-256 digests. Logs and source snapshots are in reproduction.zip. The archives contain private benchmark text, labels or model-derived material. They must stay out of source control.

## Rebuild the QQP counts independently

This optional last step applies to the **fully restored** two-panel workspace. The aggregate-only viewer and its companion CSV were created after packaging, so they are outside the archived prediction locks. In a new Colab session, place the repository copies of [question_audit.py](../lab/question_audit.py) and [question_counts.py](../lab/question_counts.py) in /content/recount. Run the following from /content.

```bash
cd reviewed
CUDA_VISIBLE_DEVICES= PYTHONPATH=. python ../recount/question_audit.py ../question-check
```

The destination must be new. The script uses the saved margins, archived grading code and the binary keys. It emits an 864-row aggregate CSV, the self-contained Verify-QQP.ipynb and a JSON check. The CSV rows report joint decision counts per class, training draw and comparator. The `twice_concordant` columns count two for each correctly ordered positive–negative pair and one for a tie. The notebook uses them to reconstruct the area under the ROC curve. Verification compares both class rates, ranking and accuracy with the original analysis. This operation does not load a transformer or modify a decision.
