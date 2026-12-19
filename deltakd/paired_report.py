"""Audit and score the two-wording follow-up with paired schedule resampling."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from .audit import _check_prediction, _read, _require
from .metrics import summarize
from .report import _write_csv

_SEEDS = (17, 42, 73)
_METHODS = ("sft", "delta")
_LABELS = {
    "test_0": "Wording 0",
    "test_1": "Wording 1",
    "single_mean": "Single-pass average",
    "ensemble": "Two-pass logit average",
    "both": "Both wordings correct",
    "flip_rate": "Question flip rate",
    "family_gap": "Wording 1 minus wording 0",
    "ensemble_gain": "Two-pass minus single-pass average",
}


def _index(rows, expected):
    stats = summarize(rows)  # Unique IDs and exactly 12 distinct cells per group.
    _require((stats["benchmark"], stats["split"]) == ("schedule", "test"),
             "expected test schedules")
    pairs = defaultdict(lambda: defaultdict(dict))
    owners, facts, initial = {}, {}, {}
    for row in rows:
        pair, family, group = row["pair_id"], row["family"], row["group"]
        _require(isinstance(pair, str) and pair and family in ("test-0", "test-1"),
                 "invalid pair or wording family")
        _require(owners.setdefault(group, (pair, family)) == (pair, family),
                 "one group belongs to different pairs or families")
        field, rule, action = row["field"], row["rule"], row["action"]
        key = field, rule, action
        options, original = row["options"], row["original"]
        changed = action == "move" and (field == "meeting" or
                                        (field == "review" and rule == "linked"))
        _require(len(options) == 2 and options[0] != options[1] and original in options
                 and changed == row["changed"]
                 and (options["AB".index(row["gold"])] != original) == changed,
                 "invalid options or rule-derived gold")
        lines = row["prompt"].splitlines()
        _require(lines and initial.setdefault(pair, lines[0]) == lines[0],
                 "inconsistent starting schedule across fields")
        fact = (options, original, row["offset_minutes"])
        _require(len(lines) >= 4 and facts.setdefault((pair, field), fact) == fact,
                 "inconsistent paired facts or option order")
        cells = pairs[pair][family]
        _require(key not in cells, "duplicate paired cell")
        cells[key] = row
    _require(len(pairs) == expected and stats["groups"] == 2 * expected,
             "unexpected number of paired schedules")
    starts = {(facts[p, "meeting"][1], facts[p, "review"][1]) for p in pairs}
    _require(len(starts) == expected, "duplicate starting schedules")
    matched = {}
    for pair, families in sorted(pairs.items()):
        _require(set(families) == {"test-0", "test-1"}, "missing wording family")
        a, b = families["test-0"], families["test-1"]
        _require(len(a) == 12 and a.keys() == b.keys(), "paired cells differ")
        matched[pair] = []
        for key, left in a.items():
            right = b[key]
            p, q = left["prompt"].splitlines(), right["prompt"].splitlines()
            _require(p[1:3] != q[1:3] and p[3:] == q[3:] and left["gold"] == right["gold"],
                     "expected two wordings of the same question")
            matched[pair].append((left["id"], right["id"]))
    return matched


def _predictions(root, source, digest):
    runs = defaultdict(dict)
    for path in sorted(root.rglob("predictions.jsonl")):
        manifest = path.with_name("manifest.json")
        cfg = {}
        if manifest.exists():
            info = json.loads(manifest.read_text(encoding="utf-8-sig"))
            cfg = info["config"]
            _require(info.get("completed") and info["hash"] == digest
                     and info["eval_rows"] == len(source), "manifest mismatch or incomplete run")
        for row in _read(path):
            method, seed, uid = row["method"], row["seed"], row["id"]
            _require(method in _METHODS and type(seed) is int and seed in _SEEDS
                     and (not cfg or (cfg["method"], cfg["seed"]) == (method, seed)),
                     "unexpected method or seed")
            run = runs[method, seed]
            _require(uid in source and uid not in run, "unknown or duplicate prediction")
            _check_prediction(row, source[uid])
            run[uid] = row
    _require(set(runs) == set(product(_METHODS, _SEEDS))
             and all(r.keys() == source.keys() for r in runs.values()),
             "incomplete coverage of methods, seeds or questions")
    return runs


def _score(run, cells):
    first = second = combined = True
    flips = 0
    for left, right in cells:
        a, b = run[left], run[right]
        first &= a["pred"] == a["gold"]
        second &= b["pred"] == b["gold"]
        flips += a["pred"] != b["pred"]
        x, y = (u / 2 + v / 2 for u, v in zip(a["logits"], b["logits"]))
        combined &= ("A" if x >= y else "B") == a["gold"]
    single = (first + second) / 2
    return dict(test_0=int(first), test_1=int(second), single_mean=single,
                ensemble=int(combined), both=int(first and second), flip_rate=flips / len(cells),
                family_gap=second - first, ensemble_gain=combined - single)


def _summary(scores, pairs, draws):
    # Each vector holds all methods and contrasts for ONE underlying schedule.
    # Average seeds within the vector, then resample whole vectors together.
    rows, columns = [], []
    for metric in _LABELS:
        row = dict(metric=metric, schedules=len(pairs), seeds=len(_SEEDS),
                   draws=draws, bootstrap_seed=42)
        values = {}
        for method in _METHODS:
            by_seed = []
            for seed in _SEEDS:
                v = [scores[method, seed, pair][metric] for pair in pairs]
                row[f"{method}_{seed}"] = fmean(v)
                by_seed.append(v)
            values[method] = list(map(fmean, zip(*by_seed)))
        for seed in _SEEDS:
            row[f"diff_{seed}"] = row[f"delta_{seed}"] - row[f"sft_{seed}"]
        values["difference"] = [d - s for d, s in zip(values["delta"], values["sft"])]
        for name, v in values.items():
            row[name] = fmean(v)
            columns.append((row, name, v))
        rows.append(row)
    population = list(zip(*(v for _, _, v in columns)))
    rng = Random(42)
    samples = [[] for _ in columns]
    for _ in range(draws):
        batch = rng.choices(population, k=len(population))
        for sample, values in zip(samples, zip(*batch)):
            sample.append(fmean(values))
    for (row, name, _), sample in zip(columns, samples):
        limits = quantiles(sample, n=40, method="inclusive")
        prefix = "" if name == "difference" else name + "_"
        row[prefix + "ci95_low"] = limits[0]
        row[prefix + "ci95_high"] = limits[-1]
    return rows


def _interval(row, name):
    prefix = "" if name == "difference" else name + "_"
    low, high = row[prefix + "ci95_low"], row[prefix + "ci95_high"]
    return f"{100 * row[name]:.2f} [{100 * low:.2f}, {100 * high:.2f}]"


def _figure(rows, output):
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return False

    ink, gray = "#142e45", "#4d6476"
    colors = {"sft": "#355d95", "delta": "#007563"}
    lookup = {row["metric"]: row for row in rows}
    measures = ("test_0", "test_1", "single_mean", "ensemble", "both")
    fig = Figure(figsize=(10.6, 5.75), facecolor="white")
    fig.text(0.02, 0.925, "Complete schedule accuracy across wordings",
             fontsize=17, color=ink, weight="bold")
    fig.text(0.02, 0.85,
             f"{rows[0]['schedules']} matched schedules   /   3 fixed seeds   /   "
             "95% paired bootstrap intervals", color=gray, fontsize=10.5)
    ax = fig.add_axes([0.29, 0.29, 0.44, 0.45])
    ax.set(xlim=(-2, 102), ylim=(4.5, -0.5), yticks=[])
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="x", labelsize=9, colors=gray, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dde5ec", linewidth=0.9)
    fig.text(0.02, 0.765, "Scoring rule", color=gray, weight="bold", fontsize=10)
    fig.text(0.86, 0.765, "●  SFT", ha="right", color=colors["sft"], weight="bold")
    fig.text(0.98, 0.765, "◆  DeltaKD", ha="right", color=colors["delta"], weight="bold")
    for i, metric in enumerate(measures):
        row = lookup[metric]
        y = 0.29 + (4.5 - i) * 0.09
        fig.text(0.02, y, _LABELS[metric], color=ink, va="center", fontsize=11)
        for method, offset, marker, x in (("sft", -0.15, "o", 0.86), ("delta", 0.15, "D", 0.98)):
            color = colors[method]
            score = row[method]
            lo, hi = row[method + "_ci95_low"], row[method + "_ci95_high"]
            ax.hlines(i + offset, 100 * lo, 100 * hi, color=color, linewidth=2.2)
            ax.scatter(score * 100, i + offset, s=55, color=color, edgecolor="white",
                       linewidth=0.8, marker=marker, zorder=3)
            fig.text(x, y, f"{score:.1%}", color=color, ha="right", va="center", fontsize=11)
    interaction = _interval(lookup["family_gap"], "difference")
    fig.text(0.02, 0.125, "Change in the DeltaKD minus SFT gap from wording 0 to wording 1"
             f"     {interaction} percentage points", color=ink, fontsize=10, weight="bold")
    fig.text(0.02, 0.055, "Each wording requires 12 correct choices. Two-pass scoring averages "
             "logits. Passing both wordings requires all 24 choices.", color=gray, fontsize=9)
    for ext in ("svg", "png"):
        fig.savefig(output / f"paired.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.22)
    return True


def _markdown(rows, digest, chart):
    interaction = next(row for row in rows if row["metric"] == "family_gap")
    lines = [
        "# Paired wording follow-up", "",
        f"Across {interaction['schedules']} matched schedules, the accuracy gap (DeltaKD minus SFT) "
        "changed from wording 0 to wording 1 by "
        f"**{_interval(interaction, 'difference')}** percentage points (95% interval).", "",
        "[Summary and seed scores](summary.csv) · [Schedule scores](pairs.csv)", "",
        *(["[![Paired schedule accuracy](paired.png)](paired.svg)", ""] if chart else []),
        "| Measure | SFT | DeltaKD | DeltaKD minus SFT |",
        "|:--|--:|--:|--:|",
    ]
    for row in rows:
        values = " | ".join(_interval(row, key) for key in (*_METHODS, "difference"))
        lines.append(f"| {_LABELS[row['metric']]} | {values} |")
    lines.extend([
        "",
        "Rates use percent and differences use percentage points. CSV values are fractions. "
        "A wording passes with all 12 answers correct. Both wordings require all 24. "
        "A flip is a different answer to the same question, regardless of correctness.", "",
        "The single-pass reference averages the two wording scores. The two-pass student "
        "averages the raw A and B logits for each question before choosing an answer. "
        "Ties go to A. This doubles the number of model queries.", "",
        f"The 95% percentile intervals use {interaction['draws']:,} paired bootstrap draws. "
        "Each draw resamples schedules while retaining both wordings, both methods and "
        "the same three training seeds (17, 42, 73). Uncertainty is conditional on those "
        "seeds and templates. This follow-up is exploratory.", "",
        f"Input fingerprint `{digest}`", "",
    ])
    return "\n".join(lines)


def build_report(source, data, output, *, expected=80, draws=10000):
    rows = _read(Path(data))
    pairs = _index(rows, expected)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    runs = _predictions(Path(source), {r["id"]: r for r in rows}, digest)
    scores = {(method, seed, pair): _score(runs[method, seed], pairs[pair])
              for method, seed, pair in product(_METHODS, _SEEDS, pairs)}
    summary = _summary(scores, pairs, draws)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", summary[0].keys(), summary)
    _write_csv(output / "pairs.csv", ("method", "seed", "pair_id", *_LABELS),
               (dict(method=m, seed=s, pair_id=p, **values)
                for (m, s, p), values in scores.items()))
    chart = _figure(summary, output)
    (output / "report.md").write_text(_markdown(summary, digest, chart), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("artifacts/paired")
    parser.add_argument("--input", type=Path, default=root / "results")
    parser.add_argument("--data", type=Path, default=root / "input.jsonl")
    parser.add_argument("--output", type=Path, default=root / "report")
    args = parser.parse_args()
    try:
        build_report(args.input, args.data, args.output)
    except (OSError, KeyError, IndexError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
