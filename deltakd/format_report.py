"""Separate time-to-letter assignment from line position on teacher validation data."""

import argparse
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

from scripts import option_probe as probe

from .audit import _check_prediction, _finite, _read, _require
from .freeze import _load, _sha
from .report import _write_csv
from .robust_report import _CASES


def _verified(root):
    output = root / "format_probe/results/format"
    meta = _load(output / "format.meta.json")
    filename = output / "format.jsonl"
    expected = dict(completed=True, model=probe.MODEL, revision=probe.REVISION,
                    seed=probe.SEED, eval_batch=probe.BATCH, source_rows=128, eval_rows=1024,
                    data_sha256=probe.DATA_SHA256, script_sha256=_sha(Path(probe.__file__)),
                    field="review", split="validation", enable_thinking=False,
                    predictions_sha256=_sha(filename))
    _require(all(meta[k] == v for k, v in expected.items()), "Unexpected run metadata")
    orig = probe.validation(root / "robust/data/mirrored.jsonl")
    remaining = {r["condition_id"]: r for row in orig for r in probe.variants(row)}
    rows = _read(filename)
    for row in rows:
        expected = remaining.pop(row["condition_id"], None)
        _require(expected is not None, "Unrecognized or duplicate condition")
        _check_prediction(row, expected)
        _require(row["seed"] == probe.SEED and row["method"] == "teacher" and
                 row["correct"] is (row["pred"] == row["gold"]) and
                 row["selected_value"] == row["options"]["AB".index(row["pred"])] and
                 0 < row["tokens"] <= 1024 and _finite(row["ab_mass"]) and
                 0 <= row["ab_mass"] <= 1.000001 and all(
                     re.fullmatch("[0-9a-f]{64}", row[key])
                     for key in ("input_sha256", "prompt_sha256")), "Invalid format prediction")
    _require(not remaining, "Missing conditions")
    return rows


def _effects(cell):
    """Index by original value's label and its physical position, not first label."""
    _require(set(cell) == set(product("AB", (0, 1))), "Unbalanced layouts")
    def flip(a, b):
        return cell[a]["selected_value"] != cell[b]["selected_value"]
    return dict(label_only=fmean(flip(("A", p), ("B", p)) for p in (0, 1)),
                line_only=fmean(flip((k, 0), (k, 1)) for k in "AB"),
                conventional_swap=flip(("A", 0), ("B", 1)))


def _tables(rows):
    summary, detail = [], []
    for prefix in ("", "choice#"):
        subset = [r for r in rows if r["prefix"] == prefix]
        questions, groups = defaultdict(dict), defaultdict(dict)
        for row in subset:
            letter = row["original_label"]
            position = int(row["first_label"] != letter)
            questions[row["id"]][letter, position] = row
            groups[row["group"]][row["rule"], row["action"], letter, position] = row["correct"]
        effects = []
        for uid, cell in questions.items():
            e = _effects(cell)
            effects.append(e)
            detail.append(dict(format=prefix or "bare", id=uid, **e))
        def all_correct(group, orders):
            return all(group[r, a, k, p] for r, a in _CASES for k, p in orders)
        layouts = list(product("AB", (0, 1)))
        regular = [("A", 0), ("B", 1)]
        canonical = [r for r in subset if r["first_label"] == "A"]
        summary.append(dict(
            format=prefix or "bare", questions=len(questions), groups=len(groups),
            ab_mass=fmean(r["ab_mass"] for r in subset),
            accuracy=fmean(r["correct"] for r in subset),
            **{k: fmean(e[k] for e in effects) for k in effects[0]},
            conventional_accuracy=fmean(r["correct"] for r in canonical),
            linked_move=fmean(r["correct"] for r in canonical if r["changed"]),
            fixed_move=fmean(r["correct"] for r in canonical
                             if r["rule"] == "fixed" and r["action"] == "move"),
            all_eight=fmean(all_correct(g, regular) for g in groups.values()),
            all_sixteen=fmean(all_correct(g, layouts) for g in groups.values()),
        ))
    return summary, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    root = parser.parse_args().root
    summary, detail = _tables(_verified(root))
    target = root / "format_probe/report"
    target.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("effects", detail)):
        _write_csv(target / f"{name}.csv", rows[0].keys(), rows)
    print(target / "summary.csv")


if __name__ == "__main__":
    main()
