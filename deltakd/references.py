"""Verify and score the two unadapted Qwen models on the frozen calendar study."""

import argparse
import csv
from pathlib import Path

from . import robust_audit, robust_report
from .audit import _read, _require
from .freeze import _load, _sha
from .report import _write_csv


_MODELS = {"base": "untuned", "teacher": "large"}
_COMPARATORS = ("consistency", "bridge")
_SCHEDULES = 64
_SEED = 42
_BATCH = 40


def _collect(results, dataset):
    def inventory(filename):
        # The separate training-data teacher extraction shares the results root.
        return {p.parent for p in results.rglob(filename)
                if not p.is_relative_to(results / "swapped")}

    expected = {results / folder for folder in _MODELS.values()}
    for filename in ("manifest.json", "predictions.jsonl"):
        _require(inventory(filename) == expected,
                 f"Missing or unexpected reference {filename}")
    _require(not inventory("steps.jsonl"), "Unexpected training log")
    runs, records = {}, {}
    for method, name in _MODELS.items():
        folder = results / name
        manifest, predictions = folder / "manifest.json", folder / "predictions.jsonl"
        hashes = _sha(manifest), _sha(predictions)
        meta = _load(manifest)
        cfg = meta["config"]
        _require(cfg["method"] == method and type(cfg["seed"]) is int and cfg["seed"] == _SEED
                 and type(cfg["eval_batch"]) is int and cfg["eval_batch"] == _BATCH,
                 f"Expected {method} with seed {_SEED} and evaluation batch {_BATCH}")
        _require(cfg["adapter"] is None and "adapter_sha256" not in meta
                 and not (folder / "adapter").exists() and not meta.get("steps")
                 and not meta.get("skipped") and "training_s" not in meta
                 and "teacher_cache_s" not in meta and not meta.get("params_trained"),
                 f"Expected unadapted inference only for {method}")
        # This verifies the model revision, canonical data fingerprint, full coverage,
        # original question metadata, gold labels, A/B logits, probabilities and argmax.
        count = robust_audit._predictions(folder, meta, dataset)
        runs[method, _SEED] = {r["id"]: r["pred"] == r["gold"] for r in _read(predictions)}
        _require(hashes == (_sha(manifest), _sha(predictions)),
                 f"Reference files changed during verification for {method}")
        records[method] = dict(
            method=method, seed=_SEED, model=meta["model"], revision=meta["revision"],
            eval_batch=_BATCH, eval_rows=count, manifest_sha256=hashes[0],
            predictions_sha256=hashes[1],
        )
    return runs, records


def _comparators(path):
    """Use only descriptive three-seed means. The probes have one inference seed."""
    scores = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as fp:
            for row in csv.DictReader(fp):
                method = row["method"]
                if method not in _COMPARATORS:
                    continue
                score = float(row["review_pass"])
                _require(method not in scores and int(row["schedules"]) == _SCHEDULES
                         and int(row["seeds"]) == len(robust_audit.SEEDS) and 0 <= score <= 1,
                         f"Invalid or duplicate robust summary for {method}")
                scores[method] = score
    return scores


def build_report(root=Path("artifacts/probe"), *, draws=10000):
    """Return aggregate tables. Neither study inputs nor adapter reports are modified."""
    root = Path(root)
    robust = root.parent / "robust"
    dataset = robust_audit._dataset(robust / "data", "heldout")
    reference = {row["id"]: row for row in dataset[2]}
    pairs, cells, copa = robust_report._validate(reference, _SCHEDULES)
    _require(len(copa) == 100, "Expected the 100 COPA validation items")
    runs, records = _collect(root / "results", dataset)
    scores = robust_report._tables(runs, tuple(_MODELS), (_SEED,), pairs, cells, copa, draws)
    controls = {r["method"]: r for r in scores["copa"]}
    comparators = _comparators(robust / "report" / "summary.csv")
    rows = []
    for arm in scores["summary"]:
        method = arm["method"]
        control = controls[method]
        row = dict(
            **records[method], input_sha256=robust_audit.INPUTS["heldout"],
            input_fingerprint=dataset[0], schedules=len(pairs),
            **{key: arm[key] for key in robust_report._METRICS},
            review_pass_ci95_low=arm["ci95_low"], review_pass_ci95_high=arm["ci95_high"],
            copa_items=control["items"], copa_accuracy=control["accuracy"],
            copa_ci95_low=control["ci95_low"], copa_ci95_high=control["ci95_high"],
            draws=draws, bootstrap_seed=robust_report._BOOTSTRAP_SEED,
        )
        for name in _COMPARATORS:
            score = comparators.get(name)
            row[f"{name}_3seed_review_pass"] = score
            row[f"{name}_minus_reference"] = None if score is None else score - arm["review_pass"]
        rows.append(row)
    styles = [dict(seed=_SEED, **r) for r in scores["families"]]
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("references", rows), ("reference_families", styles)):
        _write_csv(output / f"{name}.csv", table[0].keys(), table)
    return {"references": rows, "reference_families": styles}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/probe"))
    args = parser.parse_args(argv)
    try:
        tables = build_report(args.root)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))
    for row in tables["references"]:
        print(f"{row['method']} verified {row['eval_rows']:,} predictions, "
              f"review pass {row['review_pass']:.2%}, COPA {row['copa_accuracy']:.2%}")
    print(args.root / "report" / "references.csv")


if __name__ == "__main__":
    main()
