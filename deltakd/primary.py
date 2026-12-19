"""Estimate paired gains across matched seeds without counting a test group twice."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from .metrics import paired_bootstrap


def compare(pairs, draws=10000, bootstrap_seed=42):
    """Condition on the training seeds. Resample whole clusters jointly for all seeds."""
    if len(pairs) < 2:
        raise ValueError("At least two seed pairs are required")
    deltas, reference, sizes = {}, None, {}
    for seed, (student, baseline) in sorted(pairs.items()):
        paired_bootstrap(student, baseline, draws=2)  # Validate IDs, labels, groups, and fields.
        indexed = {r["id"]: r for r in student}
        base = {r["id"]: r for r in baseline}
        ordered = tuple((uid, r["group"], r["gold"], r["prompt"])
                        for uid, r in sorted(indexed.items()))
        if reference is not None and ordered != reference:
            raise ValueError("Unmatched evaluation questions across seeds")
        reference = ordered
        entries = defaultdict(list)
        for uid, r in indexed.items():
            b = base[uid]
            if b["prompt"] != r["prompt"] or seed != b["seed"] or seed != r["seed"]:
                raise ValueError("Prompts or paired seeds differ")
            entries[r["group"]].append((r["pred"] == r["gold"], b["pred"] == b["gold"]))
        changes = {}
        for cluster, group in entries.items():
            left, right = zip(*group)
            if student[0]["benchmark"] == "schedule":
                left, right = [all(left)], [all(right)]
            sizes[cluster] = len(left)
            changes[cluster] = (sum(left), sum(right))
        deltas[seed] = changes
    n = sum(sizes.values())
    clusters = sorted(sizes)
    observations = [(fmean(d[k][0] - d[k][1] for d in deltas.values()), sizes[k])
                    for k in clusters]
    rng = Random(bootstrap_seed)
    samples = []
    for _ in range(draws):
        effects, counts = zip(*rng.choices(observations, k=len(observations)))
        samples.append(sum(effects) / sum(counts))
    points = quantiles(samples, n=40, method="inclusive")
    scores = {s: [sum(x) / n for x in zip(*d.values())] for s, d in deltas.items()}
    mean_delta, mean_baseline = [fmean(x) for x in zip(*scores.values())]
    return dict(groups=len(clusters), denominator=n, seeds=len(scores),
                delta=mean_delta, sft=mean_baseline, difference=mean_delta - mean_baseline,
                ci95_low=points[0], ci95_high=points[-1], draws=draws,
                bootstrap_seed=bootstrap_seed, by_seed=scores)


def aggregate(root, output, seeds=(17, 42, 73)):
    tables = defaultdict(lambda: defaultdict(list))
    for file in root.rglob("predictions.jsonl"):
        for line in file.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            if r["method"] in ("sft", "delta") and r["split"] != "train":
                tables[r["benchmark"], r["split"]][r["seed"], r["method"]].append(r)
    if not tables:
        raise ValueError("No complete primary comparison")
    results = []
    for (benchmark, split), table in sorted(tables.items()):
        if set(table) != {(s, m) for m in ("sft", "delta") for s in seeds}:
            raise ValueError(f"Missing or extra methods or seeds for {benchmark} {split}")
        pairs = {s: (table[s, "delta"], table[s, "sft"]) for s in seeds}
        row = compare(pairs)
        details = row.pop("by_seed")
        results.append(dict(benchmark=benchmark, split=split, **row,
                            **{f"diff_{s}": a - b for s, (a, b) in details.items()}))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("artifacts/results"))
    p.add_argument("--output", type=Path, default=Path("artifacts/report/primary.csv"))
    args = p.parse_args()
    for row in aggregate(args.input, args.output):
        print(row["benchmark"], row["split"], "difference (percentage points)",
              round(100 * row["difference"], 2))
