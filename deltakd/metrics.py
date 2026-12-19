"""Score binary field predictions and compare two runs on paired groups."""

from collections import Counter, defaultdict
from itertools import product
from random import Random
from statistics import quantiles


_SCHEDULE = set(product(("meeting", "review", "room"), ("linked", "fixed"), ("keep", "move")))
_ACTIONS = ("rule", "action")


def _index(rows):
    """Validate one split and retain both question identity and sampling units."""
    by_id = {}
    groups = defaultdict(list)
    scope = None
    for row in rows:
        for key in ("id", "group", "split", "benchmark", "field"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"missing or invalid {key}")
        uid, benchmark = row["id"], row["benchmark"]
        if uid in by_id:
            raise ValueError(f"duplicate prediction id {uid}")
        if benchmark not in ("schedule", "multiwoz", "copa"):
            raise ValueError(f"unknown benchmark {benchmark}")
        if scope is None:
            scope = benchmark, row["split"]
        if scope != (benchmark, row["split"]):
            raise ValueError("expected a single benchmark and split")
        if row.get("gold") not in ("A", "B"):
            raise ValueError(f"invalid gold label for {uid}")
        if benchmark != "copa" and not isinstance(row.get("changed"), bool):
            raise ValueError(f"expected boolean changed for {uid}")
        by_id[uid] = row
        groups[row["group"]].append(row)
    if not by_id:
        raise ValueError("no predictions")
    if scope[0] == "schedule":
        for group, records in groups.items():
            cells = {(r["field"], r.get("rule"), r.get("action")) for r in records}
            if len(records) != len(_SCHEDULE) or cells != _SCHEDULE:
                raise ValueError(f"incomplete or duplicate schedule cells in group {group}")
    return by_id, groups, scope


def _correct(row):
    return row.get("pred") == row["gold"]


def _metric(benchmark):
    return "group_accuracy" if benchmark == "schedule" else "accuracy"


def summarize(rows):
    """Return fractional scores. Missing or invalid predictions fail their field."""
    by_id, groups, (benchmark, split) = _index(rows)
    totals, hits = Counter(), Counter()
    changed, failures = Counter(), Counter()
    invalid = 0
    for row in by_id.values():
        field = row["field"]
        ok = _correct(row)
        totals[field] += 1
        hits[field] += ok
        invalid += row.get("pred") not in ("A", "B")
        if benchmark != "copa":
            changed[row["changed"]] += 1
            failures[row["changed"]] += not ok

    correct = hits.total()
    accuracy = correct / len(by_id)
    group_accuracy = sum(all(map(_correct, g)) for g in groups.values()) / len(groups)
    metric = _metric(benchmark)
    return {
        "benchmark": benchmark,
        "split": split,
        "n": len(by_id),
        "groups": len(groups),
        "correct": correct,
        "errors": len(by_id) - correct,
        "invalid": invalid,
        "accuracy": accuracy,
        "group_accuracy": group_accuracy,
        "primary_metric": metric,
        "primary": group_accuracy if metric == "group_accuracy" else accuracy,
        "field_accuracy": {f: hits[f] / n for f, n in sorted(totals.items())},
        "changed": changed[True],
        "preserved": changed[False],
        "missed_edits": failures[True],
        "unintended_changes": failures[False],
        "missed_edit_rate": failures[True] / changed[True] if changed[True] else None,
        "unintended_change_rate": failures[False] / changed[False] if changed[False] else None,
    }


def paired_bootstrap(rows, baseline, seed=42, draws=2000):
    """Paired percentile CI for primary score of rows minus baseline.

    Sample groups with replacement. On row-accuracy benchmarks, recompute the
    denominator on each draw because dialogues can have different lengths.
    """
    if not isinstance(draws, int) or draws < 2:
        raise ValueError("draws must be an integer of at least two")
    by_id, groups, (benchmark, _) = _index(rows)
    reference, _, _ = _index(baseline)
    if by_id.keys() != reference.keys():
        raise ValueError("prediction ids must match the baseline exactly")
    keys = ("group", "benchmark", "split", "field", "gold")
    if benchmark != "copa":
        keys += ("changed",)
    if benchmark == "schedule":
        keys += _ACTIONS
    for uid, row in by_id.items():
        if any(row[k] != reference[uid].get(k) for k in keys):
            raise ValueError(f"baseline metadata mismatch for {uid}")

    metric = _metric(benchmark)
    contributions = []
    for group in sorted(groups):
        records = groups[group]
        hits = sum(map(_correct, records))
        base = sum(_correct(reference[r["id"]]) for r in records)
        n = len(records)
        if metric == "group_accuracy":
            contributions.append(((hits == n) - (base == n), 1))
        else:
            contributions.append((hits - base, n))

    def difference(sample):
        changes, counts = zip(*sample)
        return sum(changes) / sum(counts)

    rng = Random(seed)
    estimates = [difference(rng.choices(contributions, k=len(groups))) for _ in range(draws)]
    percentiles = quantiles(estimates, n=40, method="inclusive")
    return {
        "primary_metric": metric,
        "groups": len(groups),
        "difference": difference(contributions),
        "ci95": [percentiles[0], percentiles[-1]],
        "seed": seed,
        "draws": draws,
    }
