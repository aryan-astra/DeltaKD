"""Score the project's held-out Balanced COPA contrast pairs using frozen adapters."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import fmean

from .audit import _read, _require
from .balanced import CARD, URL
from .freeze import _load, _sha
from .report import _write_csv
from .robust_audit import METHODS, SEEDS, _model, _predictions
from .robust_report import _bootstrap, _BOOTSTRAP_SEED


INPUT_SHA256 = "052c740172cc2a611d4f150d4eb733c191275ce7a7118cced0a4153aa8c40df7"
PAIR_COUNT = 399
ARMS = {"base": (42,), **dict.fromkeys(METHODS, SEEDS)}
CONTRASTS = [(m, "base") for m in METHODS] + [("bridge", "consistency")]


def _dataset(path):
    _require(_sha(path) == INPUT_SHA256, "Balanced COPA input bytes changed")
    rows = _read(path)
    groups = defaultdict(dict)
    for row in rows:
        pair, role = row["group"], row["role"]
        _require(row["benchmark"] == "balanced" and row["split"] == "test"
                 and row["id"] == f"{pair}-{role}" and role in ("original", "companion")
                 and role not in groups[pair], "Duplicate or invalid contrast item")
        groups[pair][role] = row
    _require(len(groups) == PAIR_COUNT, "Wrong number of contrast pairs")
    pairs = {}
    for pair, items in sorted(groups.items()):
        _require(len(items) == 2, "Missing contrast item")
        a, b = items["original"], items["companion"]
        _require({a["gold"], b["gold"]} == {"A", "B"} and a["options"] == b["options"]
                 and a["question"] == b["question"] and a["prompt"] != b["prompt"]
                 and a["source_id"] + 1000 == b["source_id"], "Invalid paired alternatives")
        pairs[pair] = a["id"], b["id"]
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return (fingerprint, [], rows), pairs


def _collect(results, frozen, dataset):
    """Verify the entire run inventory before any partial results are published."""
    models = _load(frozen)["models"]
    expected = {(m, s) for m, seeds in ARMS.items() for s in seeds}
    _require(models.keys() == {f"{s}/{m}" for m, s in expected if m != "base"},
             "Incomplete frozen adapter inventory")
    manifests = {p.parent for p in results.rglob("manifest.json")}
    _require(manifests == {p.parent for p in results.rglob("predictions.jsonl")},
             "Unmatched manifests and prediction files")
    _require(not any(results.rglob("steps.jsonl")), "Unexpected training log")
    runs = {}
    for folder in sorted(manifests):
        meta = _load(folder / "manifest.json")
        cfg = meta["config"]
        method, seed = cfg["method"], cfg["seed"]
        key = method, seed
        _require(type(seed) is int and key in expected and key not in runs,
                 "Unexpected or duplicate method and seed")
        _require(cfg["eval_batch"] == 48 and not meta.get("steps") and not meta.get("skipped")
                 and "training_s" not in meta, "Expected frozen evaluation with batch size 48")
        if method == "base":
            _require(cfg["adapter"] is None and "adapter_sha256" not in meta,
                     "Base must have no adapter")
        else:
            digest = meta["adapter_sha256"]
            _require(cfg["adapter"] and re.fullmatch("[0-9a-f]{64}", digest)
                     and _model(meta, digest) == models[f"{seed}/{method}"],
                     f"Wrong frozen model or adapter for {method} seed {seed}")
        # Same source, revision, row count, gold, logits and A/B checks as the main study.
        _predictions(folder, meta, dataset)
        runs[key] = {r["id"]: int(r["gold"] == r["pred"])
                     for r in _read(folder / "predictions.jsonl")}
    _require(runs.keys() == expected, "Missing transfer runs")
    return runs


def _tables(runs, pairs, draws):
    by_pair, by_seed, summary = [], [], []
    vectors = {}
    for method, seeds in ARMS.items():
        scores = []
        for seed in seeds:
            run = runs[method, seed]
            passed = []
            for pair, (left, right) in pairs.items():
                a, b = run[left], run[right]
                passed.append(a * b)
                by_pair.append(dict(method=method, seed=seed, pair_id=pair,
                                    original_correct=a, companion_correct=b,
                                    both_correct=a * b, accuracy=(a + b) / 2))
            scores.append(passed)
            by_seed.append(dict(method=method, seed=seed, pairs=len(pairs), items=len(run),
                                pairs_correct=sum(passed), correct=sum(run.values()),
                                pair_accuracy=fmean(passed), accuracy=fmean(run.values())))
        # Average the fixed seeds within each pair. One unadapted run is shared
        # by all comparisons and never treated as three independent replicates.
        vectors[method] = list(map(fmean, zip(*scores, strict=True)))
        summary.append(dict(method=method, pair_accuracy=fmean(vectors[method]),
                            accuracy=fmean(r["accuracy"] for r in by_seed if r["method"] == method),
                            seeds=len(seeds), pairs=len(pairs), items=2 * len(pairs)))

    contrasts, columns = [], []
    for method, baseline in CONTRASTS:
        difference = [a - b for a, b in zip(vectors[method], vectors[baseline], strict=True)]
        columns.append(difference)
        contrasts.append(dict(method=method, baseline=baseline, metric="pair_accuracy",
                              difference=fmean(difference), pairs=len(pairs), draws=draws,
                              bootstrap_seed=_BOOTSTRAP_SEED))
    for row, (lo, hi) in zip(contrasts, _bootstrap(columns, draws), strict=True):
        row.update(ci95_low=lo, ci95_high=hi)
    return dict(summary=summary, seeds=by_seed, pairs=by_pair, contrasts=contrasts)


def _markdown(tables, draws):
    lines = [
        "# Balanced COPA retention check", "",
        "We held these questions out of the project's calendar training. They come from "
        "the published Balanced COPA training split. The base model may have seen them "
        "during pretraining. These scores describe an adapted diagnostic.", "",
        "Each pair presents two different premises with the same two choices. The correct "
        "choice changes. Pair accuracy requires both answers to be right. Item accuracy "
        "counts each answer separately.", "",
        "| Model | Pair accuracy | Item accuracy |",
        "|:--|--:|--:|",
    ]
    for row in tables["summary"]:
        lines.append(f"| {row['method'].title()} | {row['pair_accuracy']:.2%} "
                     f"| {row['accuracy']:.2%} |")
    lines.extend([
        "", "Base is the unadapted Qwen3-0.6B evaluated once. Each other row averages "
        "the frozen calendar adapters trained with seeds 17, 42 and 73.", "",
        "## Differences in pair accuracy", "",
        "| Comparison | Percentage points | 95% interval |",
        "|:--|--:|--:|",
    ])
    for row in tables["contrasts"]:
        lines.append(f"| {row['method'].title()} − {row['baseline'].title()} "
                     f"| {100 * row['difference']:+.2f} "
                     f"| [{100 * row['ci95_low']:+.2f}, {100 * row['ci95_high']:+.2f}] |")
    lines.extend([
        "", f"We resampled {tables['summary'][0]['pairs']} pairs with replacement "
        f"{draws:,} times using seed {_BOOTSTRAP_SEED}. Each draw kept the two answers, "
        "methods and fixed training seeds together. These percentile intervals describe "
        "variation across pairs and are unadjusted for multiple comparisons.", "",
        "[Summary](summary.csv) · [Seeds](seeds.csv) · [Pairs](pairs.csv) · "
        "[Differences](contrasts.csv). CSV rates and differences are fractions.", "",
        "## Data credit and changes", "",
        f"[Balanced COPA]({CARD}) by Kavumba, Inoue, Heinzerling, Singh, Reisert and Inui "
        "([2019 paper](https://aclanthology.org/D19-6004/), "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) extends COPA by "
        "Roemmele, Bejan and Gordon. We excluded pairs 401–500 from the "
        f"[published file]({URL}) because of overlap with our earlier COPA questions, "
        "and pair 381 because it repeats the premise. We trimmed whitespace, aligned "
        "choices and labels by answer text, and presented each item as an independent "
        "A/B question.", "",
    ])
    return "\n".join(lines)


def build_report(root=Path("artifacts/transfer"), *, frozen=None, output=None, draws=10000):
    _require(type(draws) is int and draws >= 2, "Expected at least two bootstrap draws")
    root = Path(root)
    frozen = Path(frozen) if frozen else root.parent / "robust" / "report" / "frozen.json"
    output = Path(output) if output else root / "report"
    dataset, pairs = _dataset(root / "data" / "balanced.jsonl")
    runs = _collect(root / "results", frozen, dataset)
    tables = _tables(runs, pairs, draws)
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        _write_csv(output / f"{name}.csv", rows[0].keys(), rows)
    (output / "report.md").write_text(_markdown(tables, draws), encoding="utf8")
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/transfer"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        tables = build_report(args.root, frozen=args.frozen, output=args.output)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Verified {len(tables['seeds'])} runs on {PAIR_COUNT} contrast pairs")


if __name__ == "__main__":
    main()
