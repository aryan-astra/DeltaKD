"""Exploratory cross-wording agreement in frozen teacher geometry on training schedules."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation, fmean
from struct import iter_unpack
from zipfile import BadZipFile, ZipFile

from . import order_probe as probe
from .audit import _require
from .report import _write_csv

_WIDTH = 2048  # Pinned Qwen3-1.7B hidden size.
_METRICS = ("R", "log_linked", "log_fixed", "cosine")


def _shift(keep, move):
    a, b = math.hypot(*keep), math.hypot(*move)
    _require(0 < a < math.inf and 0 < b < math.inf, "Zero or nonfinite teacher state")
    return [y / b - x / a for x, y in zip(keep, move, strict=True)]


def _metrics(ll, ff, lf):
    _require(ll > 0 and ff > 0, "Log energy and cosine require nonzero edits")
    return dict(R=math.sqrt(max(0., ll + ff - 2 * lf) / (ll + ff + 1e-8)),
                log_linked=math.log(ll), log_fixed=math.log(ff),
                cosine=lf / math.sqrt(ll * ff))


def _grams(path, signals):
    """Read only the pinned float32 storage. Never unpickle checkpoint metadata."""
    with ZipFile(path) as archive:
        name = "teacher/data/0"
        _require(archive.read("teacher/byteorder") == b"little", "Unexpected byte order")
        _require(archive.namelist().count(name) == 1 and len(signals) * 4 == probe.TRAIN
                 and archive.getinfo(name).file_size == 4 * probe.TRAIN * _WIDTH,
                 "Wrong teacher feature dimensions")
        states = iter_unpack(f"<{_WIDTH}f", archive.read(name))
    grams = []
    for signal in signals:
        linked = _shift(next(states), next(states))
        fixed = _shift(next(states), next(states))
        gram = tuple(math.fsum(x * y for x, y in zip(a, b, strict=True))
                     for a, b in ((linked, linked), (fixed, fixed), (linked, fixed)))
        # The original exporter reduced normalized vectors in FP32.
        _require(abs(gram[0] / 2 - signal["linked"]) < 2e-6 and
                 abs(gram[1] / 2 - signal["fixed"]) < 2e-6 and
                 abs(_metrics(*gram)["R"] - signal["relative"]) < 2e-5,
                 "Teacher features disagree with exported quartet scores")
        grams.append(gram)
    return grams


def _collision(meeting, review):
    if review["original"] in meeting["options"]:
        return "new_meeting_equals_old_review"
    if meeting["original"] in review["options"]:
        return "new_review_equals_old_meeting"
    return "none"


def _cases(rows, mirrored, swapped):
    """The pinned training file has field-major blocks of two successive quartets."""
    _require(len(rows) == 4 * len(mirrored) == 4 * len(swapped) and len(rows) % 24 == 0
             and all(row["split"] == "train" for row in rows), "Expected training pairs only")
    for i in range(0, len(rows), 24):
        meeting, review = rows[i], rows[i + 8]
        facts = meeting["prompt"].split("\n", 1)[0].rstrip(".").split(". ")
        order = [fact.partition(" ")[0].lower() for fact in facts]
        _require(sorted(order) == sorted(probe._FIELDS), "Unrecognized opening facts")
        for j in range(6):
            row = rows[i + 4 * j]
            _require(row["pair_id"] == meeting["pair_id"] and row["field"] == probe._FIELDS[j // 2]
                     and row["family"] == rows[i + 4 * (j % 2)]["family"], "Unexpected view order")
            key = dict(pair_id=row["pair_id"], field=row["field"], view=1 + j % 2,
                       family=row["family"], fact_order="-".join(order),
                       collision=_collision(meeting, review))
            a, b = mirrored[i // 4 + j], swapped[i // 4 + j]
            # Averaging the states first would lose edit energy that changes sign on reversal.
            mean = tuple((x + y) / 2 for x, y in zip(a, b, strict=True))
            for estimator, gram in (("mirrored", a), ("swapped", b), ("mean_gram", mean)):
                yield dict(key, estimator=estimator, **_metrics(*gram))


def _center(values, cases, factors):
    """Subtract additive group means pooled over both wordings, within this subset."""
    groups = defaultdict(list)
    for factor in factors:
        for i, case in enumerate(cases):
            groups[factor, case[factor]].append(i)
    residual = values.copy()
    for _ in range(100):
        largest = 0.
        for indices in groups.values():
            offset = fmean(residual[i] for i in indices)
            largest = max(largest, abs(offset))
            for i in indices:
                residual[i] -= offset
        if largest < 1e-12:
            return residual
    raise ValueError("Group centering failed to converge")


def _pearson(values):
    a, b = values[::2], values[1::2]
    if len(a) < 2 or any(max(v) - min(v) < 1e-10 for v in (a, b)):
        return None
    return correlation(a, b)


def _summarize(cases):
    groups = defaultdict(list)
    for case in cases:
        field, estimator = case["field"], case["estimator"]
        groups[field, estimator, "all"].append(case)
        if case["collision"] == "none":
            groups[field, estimator, "no_collision"].append(case)
    for (field, estimator, subset), rows in groups.items():
        _require(all(a["pair_id"] == b["pair_id"] and (a["view"], b["view"]) == (1, 2)
                     and a["family"] != b["family"]
                     for a, b in zip(rows[::2], rows[1::2], strict=True)), "Unpaired wordings")
        for metric in _METRICS:
            x = [row[metric] for row in rows]
            yield dict(field=field, estimator=estimator, subset=subset, metric=metric,
                       schedules=len(rows) // 2, raw_r=_pearson(x),
                       style_r=_pearson(_center(x, rows, ("family",))),
                       style_fact_r=_pearson(_center(x, rows, ("family", "fact_order"))))


def report(root):
    original, reverse, payload = probe._inputs(root)
    _require((root / "probe/data/swapped.jsonl").read_bytes() == payload,
             "Swapped input differs from exact reversal")
    left, right = root / "robust/results/teacher", root / "probe/results/swapped"
    train, s1, first = probe._teacher(left, original)
    _, s2, second = probe._teacher(right, reverse)
    _require(first["eval_batch"] == second["eval_batch"], "Teacher batch sizes differ")
    cases = list(_cases(train, _grams(left / "teacher.pt", s1), _grams(right / "teacher.pt", s2)))
    stats = list(_summarize(cases))
    collisions = {c["pair_id"]: c["collision"] for c in cases}
    result = dict(
        scope="Exploratory frozen teacher geometry on training schedules only",
        mirrored=first, swapped=second, hidden_width=_WIDTH,
        schedules_by_collision=dict(Counter(collisions.values())),
        definitions=[
            "Each r compares two wording families by Pearson correlation across schedules.",
            "Mirrored and swapped each vary both wording and order. mean_gram averages the "
            "two orders of each wording before computing the four metrics.",
            "L and F are move minus keep differences of unit states. For Gram entries "
            "ll=L.L, ff=F.F, lf=L.F, R=sqrt((ll+ff-2lf)/(ll+ff+1e-8)). "
            "The other metrics are ln(ll), ln(ff) and lf/sqrt(ll*ff).",
            "no_collision excludes new times equal to the other event's original time.",
            "style_r removes family means. style_fact_r removes additive family and opening "
            "fact-order means by alternating centering within each subset, pooling both views.",
            "Null or empty r indicates fewer than two schedules or near-constant values.",
            "Room is an unchanged control. Agreement can reflect shared wording or values "
            "even when teacher answers are wrong.",
            "These in-sample comparisons use overlapping subsets and fixed templates. "
            "No confidence intervals, significance tests or claims of transfer are implied.",
        ], metrics=stats)
    out = root / "probe/report"
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "geometry_cases.csv", cases[0].keys(), cases)
    _write_csv(out / "geometry.csv", stats[0].keys(), stats)
    path = out / "geometry.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    try:
        report(args.root)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
