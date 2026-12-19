"""Probe a frozen teacher under choice reversal. Only training schedules enter the estimates."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from struct import iter_unpack
from zipfile import BadZipFile, ZipFile

from .audit import _check_prediction, _finite, _read, _require
from .freeze import _load, _sha
from .report import _write_csv
from .robust_audit import INPUTS, TEACHER, TRAIN, VALIDATION
from .robust_inputs import swap
from .robust_report import _BOOTSTRAP_SEED, _bootstrap

_FIELDS = ("meeting", "review", "room")
_CELLS = (("linked", "keep"), ("linked", "move"), ("fixed", "keep"), ("fixed", "move"))
_OUTPUT = ("accuracy", "order_flip", "linked_move_original_A", "linked_move_original_B",
           "linked_move_A_minus_B", "quartet_pass", "both_orders_pass")
_FEATURE = ("order_abs_change_R", "wording_abs_change_R", "wording_minus_order_R",
            "wording_abs_change_same_order_R", "order_A_minus_B_R")


def _inputs(root):
    path = root / "robust/data/mirrored.jsonl"
    _require(_sha(path) == INPUTS["mirrored"], "Original input differs from the study")
    original = _read(path)
    _require(len(original) == TRAIN + VALIDATION and
             all(r["benchmark"] == "schedule" and
                 r["split"] == ("train" if i < TRAIN else "validation")
                 for i, r in enumerate(original)), "Wrong schedule split")
    reverse = [swap(row) for row in original]
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in reverse).encode()
    return original, reverse, payload


def prepare(root):
    original, _, payload = _inputs(root)
    path = root / "probe/data/swapped.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fp:
        fp.write(payload)
    print(path, len(original), hashlib.sha256(payload).hexdigest())
    return path


def _check_cache(path, predictions, signals):
    """Check the three exported arrays in the pinned experiment's torch.save layout.

    Read only flat float32 buffers. Never execute the checkpoint pickle.
    """
    arrays = {
        1: [x for s in signals for x in (s["linked"], s["fixed"])],
        2: [x for p in predictions for x in p["logits"]],
        3: [s["relative"] for s in signals],
    }
    with ZipFile(path) as archive:
        _require(archive.read("teacher/byteorder") == b"little", "Unexpected cache format")
        for index, expected in arrays.items():
            info = archive.getinfo(f"teacher/data/{index}")
            _require(info.file_size == 4 * len(expected), "Wrong teacher cache dimensions")
            actual = [x for x, in iter_unpack("<f", archive.read(info))]
            _require(actual == expected, f"Teacher cache mismatch in buffer {index}")


def _teacher(folder, rows):
    meta = _load(folder / "manifest.json")
    cfg = meta["config"]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    _require(meta["completed"] is True and meta["hash"] == digest and
             (meta["model"], meta["revision"]) == TEACHER and
             (meta["train_rows"], meta["eval_rows"]) == (TRAIN, VALIDATION) and
             (cfg["method"], cfg["seed"], cfg["layer"], cfg["adapter"]) ==
             ("teacher", 42, 21, None) and not meta.get("steps"), "Wrong teacher manifest")
    # The exporter appends the evaluation split. Check its boundary, ignore its outcomes.
    predictions = _read(folder / "predictions.jsonl")
    _require(len(predictions) == len(rows) and
             all(r["split"] == "validation" for r in predictions[TRAIN:]),
             "Unexpected prediction count or split")
    predictions = predictions[:TRAIN]
    for row, source in zip(predictions, rows[:TRAIN], strict=True):
        _check_prediction(row, source)
        _require(row["method"] == "teacher" and type(row["seed"]) is int and
                 row["seed"] == cfg["seed"], "Unexpected prediction method or seed")

    signals = _read(folder / "signals.jsonl")
    _require(len(signals) == TRAIN // 4, "Wrong signal count")
    for s, row in zip(signals, rows[:TRAIN:4], strict=True):
        _require((s["group"], s["field"]) == (row["group"], row["field"]),
                 "Unexpected signal group or field")
        a, b, d, r = (s[k] for k in ("linked", "fixed", "delta", "relative"))
        _require(all(map(_finite, (a, b, d, r))) and
                 min(a, b) >= -1e-6 and max(a, b) <= 2 + 1e-6 and
                 math.isclose(a - b, d, abs_tol=1e-6) and 0 <= r <= math.sqrt(2) + 1e-6,
                 "Invalid signal values")
    _check_cache(folder / "teacher.pt", predictions, signals)
    provenance = dict(dataset_hash=digest, eval_batch=cfg["eval_batch"],
                      files={name: _sha(folder / name) for name in
                             ("manifest.json", "signals.jsonl", "predictions.jsonl", "teacher.pt")})
    return predictions, signals, provenance


def _case(pair, field, styles, views):
    """A and B index the position of the original calendar value, never the run name."""
    case = dict(pair_id=pair, field=field, family_1=styles[0], family_2=styles[1])
    choices, hits, r = {}, {}, {}
    for i, family in enumerate(styles, 1):
        for pos in "AB":
            rows, r[i, pos] = views[pair, field, family, pos]
            _require([(a["rule"], a["action"]) for a in rows] == list(_CELLS) and
                     all(a["options"]["AB".index(pos)] == a["original"] for a in rows),
                     "Broken rule/action quartet")
            choices[i, pos] = [a["options"]["AB".index(a["pred"])] for a in rows]
            hits[i, pos] = [a["pred"] == a["gold"] for a in rows]
            case[f"R_{i}_{pos}"] = r[i, pos]
            case[f"correct_{i}_{pos}"] = sum(hits[i, pos])
    a, b = (fmean(hits[i, pos][1] for i in (1, 2)) for pos in "AB")
    flip = fmean(x != y for i in (1, 2) for x, y in zip(choices[i, "A"], choices[i, "B"]))
    order = fmean(abs(r[i, "A"] - r[i, "B"]) for i in (1, 2))
    wording = abs(fmean(r[1, pos] - r[2, pos] for pos in "AB"))
    return dict(case,
                accuracy=fmean(sum(h) / 4 for h in hits.values()), order_flip=flip,
                linked_move_original_A=a, linked_move_original_B=b, linked_move_A_minus_B=a - b,
                quartet_pass=fmean(all(h) for h in hits.values()),
                both_orders_pass=fmean(all(hits[i, "A"] + hits[i, "B"]) for i in (1, 2)),
                order_abs_change_R=order, wording_abs_change_R=wording,
                wording_minus_order_R=wording - order,
                wording_abs_change_same_order_R=fmean(abs(r[1, p] - r[2, p]) for p in "AB"),
                order_A_minus_B_R=fmean(r[i, "A"] - r[i, "B"] for i in (1, 2)))


def _cases(runs):
    views, styles = {}, {}
    for predictions, signals, _ in runs:
        for j, signal in enumerate(signals):
            block = predictions[4 * j:4 * j + 4]
            row = block[0]
            pair, family, field = row["pair_id"], row["family"], row["field"]
            pos = "AB"[row["options"].index(row["original"])]
            key = pair, field, family, pos
            _require(key not in views and field in _FIELDS and
                     all((q["pair_id"], q["field"], q["family"]) == key[:3] for q in block),
                     "Duplicate or unmatched field quartet")
            views[key] = block, signal["relative"]
            styles.setdefault(pair, {})[family] = None
    _require(len(styles) * 24 == TRAIN and all(len(v) == 2 for v in styles.values()),
             "Wrong schedule or style count")
    return [_case(pair, field, list(styles[pair]), views)
            for pair in sorted(styles) for field in _FIELDS]


def _summarize(cases, draws):
    # One row per schedule and field. Share bootstrap indices across every measure.
    _require(type(draws) is int and draws >= 2, "Need at least two bootstrap draws")
    stats, columns = {}, {}
    for field in _FIELDS:
        group = [case for case in cases if case["field"] == field]
        n = len(group)
        stats[field] = dict(schedules=n, questions_per_run=8 * n, output={}, feature={}, ci95={})
        for section, metrics in (("output", _OUTPUT), ("feature", _FEATURE)):
            for metric in metrics:
                values = [case[metric] for case in group]
                stats[field][section][metric] = fmean(values)
                columns[field, metric] = values
        # The six proportions use different denominators, unlike the paired contrasts.
        trials = dict(accuracy=16, order_flip=8, linked_move_original_A=2,
                      linked_move_original_B=2, quartet_pass=4, both_orders_pass=2)
        stats[field]["counts"] = {
            metric: dict(count=round(sum(columns[field, metric]) * size), total=n * size)
            for metric, size in trials.items()
        }
    for (field, metric), bounds in zip(columns, _bootstrap(columns.values(), draws), strict=True):
        stats[field]["ci95"][metric] = list(bounds)
    return stats


def report(root, draws=10000):
    original, reverse, payload = _inputs(root)
    swapped = root / "probe/data/swapped.jsonl"
    _require(swapped.read_bytes() == payload, "Swapped input differs from exact reversal")
    runs = (_teacher(root / "robust/results/teacher", original),
            _teacher(root / "probe/results/swapped", reverse))
    cases = _cases(runs)
    summary = dict(
        scope="Exploratory teacher diagnostic on training schedules only",
        model=TEACHER[0], revision=TEACHER[1], layer=21, training_rows_per_run=TRAIN,
        bootstrap=dict(draws=draws, seed=_BOOTSTRAP_SEED, unit="starting schedule",
                       interval="95% paired percentile, fixed training styles"),
        definitions=[
            "A/B indexes the original value's position. A linked move changes meeting and review.",
            "The six output rates use the denominators in counts. Contrasts subtract fractions.",
            "order_flip compares selected values for the same question after reversing choices.",
            "quartet_pass requires 4/4 in one order. both_orders_pass requires 8/8 per wording.",
            "order_abs_change_R averages absolute changes under reversal within each wording.",
            "wording_abs_change_R compares the two wording means after averaging R over order.",
            "wording_abs_change_same_order_R takes absolute differences before averaging.",
            "R measures relative hidden movement. It does not score answer correctness.",
            "Intervals resample whole schedules. Zero observed successes can give [0, 0].",
        ],
        mirrored=runs[0][2], swapped=runs[1][2], swapped_sha256=_sha(swapped),
        fields=_summarize(cases, draws))
    output = root / "probe/report"
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "cases.csv", cases[0].keys(), cases)
    path = output / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "report"))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args(argv)
    try:
        if args.stage == "prepare":
            prepare(args.root)
        else:
            report(args.root, args.draws)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
