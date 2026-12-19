"""Explore phrasing ensembles after the primary test. All subsets receive the same weight."""

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

from .audit import _read, _require
from .report import _write_csv
from .robust_audit import METHODS, SEEDS, verify
from .robust_report import _CASES, _FAMILIES, _bootstrap

_KEYS = ("pass8", "pass4", "accuracy", "linked_move", "fixed_move", "flip", "ties")


def _pool(views, gold_a):
    _require(len(gold_a) == 8, "Missing gold labels")
    scores = tuple(fmean(column) for column in zip(*views, strict=True))
    _require(len(scores) == 8 and all(map(math.isfinite, scores)), "Invalid panel")
    # Pool the raw A-minus-B margins before consulting labels. A wins exact ties.
    hits = [(margin >= 0) == gold for margin, gold in zip(scores, gold_a)]
    return dict(pass8=int(all(hits)), pass4=(all(hits[:4]) + all(hits[4:])) / 2,
                accuracy=fmean(hits), linked_move=fmean(hits[1::4]), fixed_move=fmean(hits[3::4]),
                flip=fmean(a != b for a, b in zip(hits[:4], hits[4:])),
                ties=fmean(score == 0 for score in scores))


def _summarize(views, labels, k):
    choices = list(combinations(views, k))
    _require(choices, "No such subset")
    values = [_pool(c, labels) for c in choices]
    return {key: fmean(r[key] for r in values) for key in _KEYS}


def _examples(path):
    raw = defaultdict(dict)
    for row in _read(path):
        if row["field"] != "review":
            continue
        key = (row["reversed"], row["rule"], row["action"])
        panel = raw[row["pair_id"], row["family"]]
        _require(key not in panel and type(key[0]) is bool, "Duplicate or invalid question")
        panel[key] = row
    cases = sorted({case for case, _ in raw})
    _require(len(cases) == 64 and set(raw) == set(product(cases, _FAMILIES)),
             "Incomplete schedule coverage")
    order = [(rev, r, a) for rev in (False, True) for r, a in _CASES]
    for case in cases:
        panels = [raw[case, f] for f in _FAMILIES]
        for key in order:
            values = {(tuple(panel[key]["options"]), panel[key]["gold"]) for panel in panels}
            _require(len(values) == 1, "Choice values or labels vary across wordings")
        _require(all(set(panel) == set(order) for panel in panels), "Unexpected conditions")
        margins = [[panel[key]["logits"][0] - panel[key]["logits"][1] for key in order]
                   for panel in panels]
        yield case, margins, [panels[0][key]["gold"] == "A" for key in order]


def build(root):
    verify(root, True)
    groups = defaultdict(dict)
    cases = []
    for file in sorted((root / "results/final").glob("*/predictions.jsonl")):
        with file.open(encoding="utf8") as f:
            first = json.loads(next(f))
        m, seed = first["method"], first["seed"]
        for case, views, labels in _examples(file):
            for k in range(1, 7):
                row = dict(method=m, seed=seed, pair_id=case, calls=k, subsets=math.comb(6, k),
                           **_summarize(views, labels, k))
                groups[m, k][case, seed] = row
                cases.append(row)
    _require(len(cases) == 5 * 3 * 64 * 6, "Missing groups")
    summary = []
    for m in METHODS:
        ids = sorted({case for case, _ in groups[m, 1]})
        for k in range(1, 7):
            scores = groups[m, k]
            paired = [fmean(scores[i, s]["pass8"] - groups[m, 1][i, s]["pass8"]
                            for s in SEEDS) for i in ids]
            (lo, hi), = _bootstrap([paired], 10000)
            summary.append(dict(method=m, calls=k, subsets=math.comb(6, k),
                                **{name: fmean(r[name] for r in scores.values()) for name in _KEYS},
                                vs_single=fmean(paired), ci95_low=lo, ci95_high=hi,
                                **{f"pass8_{s}": fmean(scores[i, s]["pass8"] for i in ids)
                                   for s in SEEDS}))
    out = root / "report"
    for name, rows in (("summary", summary), ("cases", cases)):
        _write_csv(out / f"wording-{name}.csv", rows[0].keys(), rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/robust"))
    for r in build(parser.parse_args().root):
        if r["calls"] in (1, 6):
            print(r["method"], r["calls"], *(f"{r[k]:.2%}" for k in
                  ("pass8", "vs_single", "ci95_low", "ci95_high")))


if __name__ == "__main__":
    main()
