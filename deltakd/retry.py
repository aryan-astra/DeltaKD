"""Decompose both-order failures and simulate costs using validation-only retry cutoffs."""

import argparse
import json
from collections import defaultdict
from itertools import product
from math import prod
from pathlib import Path
from statistics import fmean, quantiles

from .audit import _require
from .calibration import _CELLS, _folders, _margin, _reviews
from .freeze import _load, _sha
from .report import _write_csv
from .robust_audit import METHODS, SEEDS
from .robust_inputs import swap
from .robust_report import _FAMILIES, _bootstrap


def _threshold(rows):
    _require(len(rows) == 128 and all(
        r["field"] == "review" and r["split"] == "validation" and not r.get("reversed")
        for r in rows), "Cutoff requires 128 original validation reviews")
    return quantiles([abs(_margin(r)) for r in rows], n=4, method="inclusive")[0]


def _inventory(results):
    targets, reference = {}, {}
    for key, (folder, _) in _folders(results, False).items():
        rows = _reviews(folder, key, "validation", reference)
        targets[f"{key[0]}/{key[1]}"] = dict(
            threshold=_threshold(rows), validation=len(rows),
            validation_sha256=_sha(folder / "predictions.jsonl"),
            adapter_sha256=_sha(folder / "adapter" / "adapter_model.safetensors"))
    return dict(rule="inclusive first quartile of absolute margin, retry ties", models=targets)


def _decide(first, other, threshold):
    """No label or metadata is available to the policy. The two orders are opposite."""
    initial = first >= 0
    retry = abs(first) <= threshold
    both = first > other if first != other else initial
    return initial, retry, both


def _panel(panel, threshold):
    expected = {(r, a, rev) for r, a in _CELLS for rev in (False, True)}
    _require(set(panel) == expected, "Incomplete review panel")
    by_start = [[], []]
    for r, a in _CELLS:
        left, right = [panel[r, a, rev] for rev in (False, True)]
        reverse = swap(left)
        _require(all(reverse[k] == right[k] for k in ("options", "gold", "prompt", "original")),
                 "Choices do not match on reversal")
        for i, (first, other) in enumerate(((left, right), (right, left))):
            one, retry, both = _decide(_margin(first), _margin(other), threshold)
            gold = first["gold"] == "A"
            by_start[i].append((one == gold, retry, both == gold))
    return by_start


def _score(starts, p):
    """Integrate over independent random retries instead of simulating coin flips."""
    _require(0 <= p <= 1 and len(starts) == 2 and all(len(s) == 4 for s in starts),
             "Expected two orders of four decisions and a valid probability")
    clean = all(v[0] for s in starts for v in s)
    possible = all(x[0] or y[0] for x, y in zip(*starts))
    single = [all(x[0] for x in s) for s in starts]
    retry = [all(both if flag else one for one, flag, both in s) for s in starts]
    random = fmean(prod((1 - p) * one + p * both for one, _, both in s) for s in starts)
    return dict(
        complete=int(clean), recoverable=int(possible and not clean),
        stable_error=int(not possible), oracle=int(possible),
        retry_rate=fmean(v[1] for s in starts for v in s),
        single=fmean(single), selective=fmean(retry), random_expected=random,
        always=fmean(all(v[2] for v in s) for s in starts),
        rescued=fmean(y and not x for x, y in zip(single, retry)),
        harmed=fmean(x and not y for x, y in zip(single, retry)),
        vs_random=fmean(retry) - random, vs_single=fmean(retry) - fmean(single),
    )


def _mean(rows, keys):
    return {k: fmean(r[k] for r in rows) for k in keys}


def _tables(results, locked):
    reference, samples, runs, cases = {}, [], [], []
    for key, (folder, meta) in _folders(results, True).items():
        method, seed = key
        lock = locked["models"][f"{method}/{seed}"]
        _require(meta["adapter_sha256"] == lock["adapter_sha256"], "Adapter mismatch")
        panels = defaultdict(dict)
        for r in _reviews(folder, key, "test", reference):
            panel = panels[r["pair_id"], r["family"]]
            cell = r["rule"], r["action"], r["reversed"]
            _require(type(cell[-1]) is bool and cell not in panel, "Invalid or duplicate review")
            panel[cell] = r
        ids = sorted({pair for pair, _ in panels})
        _require(len(ids) == 64 and set(panels) == set(product(ids, _FAMILIES)), "Wrong panel IDs")
        orders = {k: _panel(v, lock["threshold"]) for k, v in panels.items()}
        p = fmean(flag for starts in orders.values() for s in starts for _, flag, _ in s)
        per_run = []
        for pair in ids:
            group = []
            for style in _FAMILIES:
                record = _score(orders[pair, style], p)
                group.append(record)
                samples.append(dict(method=method, seed=seed, pair_id=pair, style=style, **record))
            metrics = tuple(group[0])
            row = dict(method=method, seed=seed, pair_id=pair, **_mean(group, metrics))
            cases.append(row)
            per_run.append(row)
        runs.append(dict(method=method, seed=seed, threshold=lock["threshold"],
                         **_mean(per_run, metrics)))
    summary = []
    for method in METHODS:
        scores = [r for r in runs if r["method"] == method]
        row = dict(method=method, **_mean(scores, metrics))
        groups = defaultdict(list)
        for case in cases:
            if case["method"] == method:
                groups[case["pair_id"]].append(case)
        _require(len(groups) == 64 and all(len(g) == len(SEEDS) for g in groups.values()),
                 "Unmatched schedules across seeds")
        columns = ("vs_random", "vs_single", "recoverable", "stable_error")
        vectors = [[fmean(c[k] for c in g) for g in groups.values()] for k in columns]
        for k, (lo, hi) in zip(columns, _bootstrap(vectors, 10000), strict=True):
            row[k + "_low"], row[k + "_high"] = lo, hi
        summary.append(row)
    return dict(summary=summary, runs=runs, schedules=cases, panels=samples)


def run(root, final=False):
    report, results = root / "report", root / "results"
    lock = report / "retry.json"
    inventory = _inventory(results)
    if not final:
        _require(not (results / "final").exists(), "Refusing to fit after test download")
        report.mkdir(parents=True, exist_ok=True)
        if not lock.exists():
            with lock.open("x", encoding="utf8") as f:
                json.dump(inventory, f, indent=2, sort_keys=True, allow_nan=False)
                f.write("\n")
    _require(_load(lock) == inventory, "Validation cutoffs or model fingerprints changed")
    if not final:
        return lock
    for name, rows in _tables(results, inventory).items():
        _write_csv(report / f"retry-{name}.csv", rows[0].keys(), rows)
    return report / "retry-summary.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/robust"))
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    print(run(args.root, args.final))


if __name__ == "__main__":
    main()
