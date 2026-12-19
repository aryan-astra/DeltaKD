"""Exploratory position correction. Lock validation offsets before scoring final runs."""

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

from .audit import _check_prediction, _finite, _read, _require
from .freeze import _load, _sha
from .report import _write_csv
from .robust_audit import METHODS, SEEDS
from .robust_inputs import swap


_PENALTY = 0.005
_CELLS = tuple(product(("linked", "fixed"), ("keep", "move")))
_METRICS = ("raw_pass4", "calibrated_pass4", "symmetrized_pass4",
            "raw_pass8", "calibrated_pass8", "raw_flip", "calibrated_flip",
            "symmetrized_tie_rate")


def _sigmoid(x):
    z = math.exp(-abs(x))
    return 1 / (1 + z) if x >= 0 else z / (1 + z)


def _margin(row):
    a, b = row["logits"]
    _require(_finite(a) and _finite(b) and math.isfinite(a - b), "Invalid candidate logits")
    return a - b


def fit_offset(rows):
    """Minimize mean validation BCE plus 0.005 b² by solving its derivative."""
    samples = []
    for row in rows:
        _require(row["benchmark"] == "schedule" and row["split"] == "validation"
                 and row["field"] == "review" and not row.get("reversed")
                 and row["gold"] in ("A", "B"), "Expected validation review questions only")
        samples.append((_margin(row), int(row["gold"] == "A")))
    _require(samples, "No calibration samples")
    lo, hi = -100.0, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2
        gradient = fmean(_sigmoid(d + mid) - y for d, y in samples) + 2 * _PENALTY * mid
        if gradient == 0:
            return mid
        if gradient > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _folders(results, final):
    folders = {}
    root = results / "final" if final else results
    for file in sorted(root.rglob("manifest.json")):
        if not final and (results / "final" in file.parents
                          or not file.with_name("steps.jsonl").is_file()):
            continue
        meta = _load(file)
        cfg = meta["config"]
        key = cfg["method"], cfg["seed"]
        _require(meta.get("completed") and key not in folders, "Incomplete or duplicate run")
        _require(bool(cfg.get("adapter")) == final, "Unexpected adapter use")
        folders[key] = file.parent, meta
    missing = set(product(METHODS, SEEDS)) - folders.keys()
    _require(not missing, f"Missing adapters: {sorted(missing)}")
    _require(len(folders) == len(METHODS) * len(SEEDS), "Unexpected study adapter")
    return folders


def _reviews(folder, key, split, reference):
    """Check the same review prompts are used for every method and seed."""
    rows = []
    ids = set()
    for row in _read(folder / "predictions.jsonl"):
        if split == "validation":
            _require(row["split"] == split and row["benchmark"] == "schedule",
                     "Non-validation data in development predictions")
        if row["field"] != "review":
            continue
        _require(row["split"] == split and row["benchmark"] == "schedule"
                 and (row["method"], row["seed"]) == key, "Wrong run or split")
        uid = row["id"]
        _require(uid not in ids, "Duplicate review prediction")
        ids.add(uid)
        fields = ("prompt", "gold", "pair_id", "family", "rule", "action", "options", "original")
        question = {k: row[k] for k in fields}
        _check_prediction(row, reference.setdefault(uid, question))
        rows.append(row)
    _require(ids == reference.keys(), "Review questions do not match across adapters")
    return rows


def _inventory(results):
    offsets, reference = {}, {}
    for key, (folder, _) in _folders(results, False).items():
        rows = _reviews(folder, key, "validation", reference)
        _require(len(rows) == 128 and sum(r["gold"] == "A" for r in rows) == 64,
                 "Expected 128 balanced validation review questions")
        method, seed = key
        offsets[f"{method}/{seed}"] = dict(
            b=fit_offset(rows), validation_n=len(rows),
            predictions_sha256=_sha(folder / "predictions.jsonl"),
            adapter_sha256=_sha(folder / "adapter" / "adapter_model.safetensors"),
        )
    return dict(study="exploratory validation-only position offset", version=1,
                penalty=_PENALTY, bounds=[-100, 100], offsets=offsets)


def _panel_scores(panel, b):
    """Four semantic questions, independently presented in both option orders."""
    _require(set(panel) == {(r, a, rev) for r, a in _CELLS for rev in (True, False)},
             "Incomplete original/reversed review quartet")
    scores = {}
    pairs = []
    for rule, action in _CELLS:
        orig, rev = (panel[rule, action, order] for order in (False, True))
        expected = swap(orig)
        _require(all(rev[k] == expected[k] for k in ("gold", "options", "prompt", "original")),
                 "Review pair differs beyond option order")
        pairs.append((_margin(orig), _margin(rev), orig["gold"] == "A"))

    for name, offset in (("raw", 0.0), ("calibrated", b)):
        first = [(d + offset >= 0) == a for d, _, a in pairs]
        second = [(e + offset >= 0) != a for _, e, a in pairs]
        scores[name + "_pass4"] = (all(first) + all(second)) / 2
        scores[name + "_pass8"] = int(all(first) and all(second))
        # Opposite gold labels make differing correctness exactly a semantic flip.
        scores[name + "_flip"] = fmean(x != y for x, y in zip(first, second))
    scores["symmetrized_pass4"] = int(all((d - e >= 0) == a for d, e, a in pairs))
    scores["symmetrized_tie_rate"] = fmean(d == e for d, e, _ in pairs)
    return scores


def _mean(scores):
    return {k: fmean(row[k] for row in scores) for k in _METRICS}


def _tables(results, lock):
    pairs, seeds, methods = [], [], []
    reference = {}
    folders = _folders(results, True)
    for method in METHODS:
        by_seed = []
        for seed in SEEDS:
            key = method, seed
            folder, meta = folders[key]
            item = lock["offsets"][f"{method}/{seed}"]
            _require(meta.get("adapter_sha256") == item["adapter_sha256"],
                     "Inference adapter differs from calibrated adapter")
            panels = defaultdict(dict)
            for row in _reviews(folder, key, "test", reference):
                panel = panels[row["pair_id"], row["family"]]
                cell = row["rule"], row["action"], row["reversed"]
                _require(type(cell[-1]) is bool and cell not in panel, "Duplicate or invalid cell")
                panel[cell] = row
            case_ids = sorted({p for p, _ in panels})
            styles = [f"test-{i}" for i in range(6)]
            _require(len(case_ids) == 64 and set(panels) == set(product(case_ids, styles)),
                     "Expected all 64 schedules and six styles")
            by_case = []
            for pair in case_ids:
                scores = [_panel_scores(panels[pair, style], item["b"]) for style in styles]
                row = dict(method=method, seed=seed, pair_id=pair, **_mean(scores))
                pairs.append(row)
                by_case.append(row)
            run = dict(method=method, seed=seed, b=item["b"], **_mean(by_case))
            seeds.append(run)
            by_seed.append(run)
        methods.append(dict(method=method, **_mean(by_seed)))
    return methods, seeds, pairs


def _markdown(methods):
    lines = [
        "# Exploratory review calibration and answer order",
        "",
        "Each adapter has one offset fitted to 128 validation review decisions, with "
        "64 correct A answers. Minimize mean binary cross entropy plus 0.005 times "
        "the squared offset. Add it to the A minus B logit margin at inference.",
        "",
        "The table averages 64 schedules, six wordings and three seeds. A 4/4 pass "
        "requires every rule and request combination to be correct. The first two "
        "columns average those pass rates over the two option orders. Each individual "
        "decision uses one model call. The two-pass column subtracts the reversed "
        "margin from the original before choosing. Exact ties select the original A.",
        "",
        "| Method | Raw 4/4 | Calibrated 4/4 | Two-pass 4/4 | Raw 8/8 | Calibrated 8/8 "
        "| Raw flips | Calibrated flips |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in methods:
        values = " | ".join(f"{row[k]:.2%}" for k in _METRICS[:-1])
        lines.append(f"| {row['method']} | {values} |")
    lines += [
        "",
        "An 8/8 pass requires both orders to pass independently. A flip means a "
        "different review time was chosen after reversing the options. Agreement "
        "can include two wrong choices. This exploratory analysis leaves the "
        "frozen primary comparison unchanged.",
        "",
        "[Locked offsets](calibration.json) · [Method averages](calibration-methods.csv) · "
        "[Seeds](calibration-seeds.csv) · [Schedules](calibration-pairs.csv)",
        "",
    ]
    return "\n".join(lines)


def run(root, final=False):
    root = Path(root)
    results, report = root / "results", root / "report"
    path = report / "calibration.json"
    if final:
        _require(path.is_file(), "Missing pre-evaluation calibration lock")
    else:
        _require(not (results / "final").exists(), "Cannot fit after evaluation")
    expected = _inventory(results)
    if path.exists():
        locked = _load(path)
        _require(locked == expected, "Calibration lock or development files changed")
    else:
        report.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as fp:
            json.dump(expected, fp, sort_keys=True, indent=2, allow_nan=False)
            fp.write("\n")
    if not final:
        return path

    tables = _tables(results, locked)
    for name, rows in zip(("methods", "seeds", "pairs"), tables):
        _write_csv(report / f"calibration-{name}.csv", rows[0].keys(), rows)
    output = report / "calibration.md"
    output.write_text(_markdown(tables[0]), encoding="utf8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/robust"))
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.final))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
