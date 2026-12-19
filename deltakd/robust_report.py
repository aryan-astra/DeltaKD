"""Paired analysis of the six-wording, two-option-order calendar study."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from .audit import _check_prediction, _read, _require
from .report import _write_csv

_SEEDS = (17, 42, 73)
_METHODS = ("plain", "mirror", "consistency", "bridge", "permuted")
_FAMILIES = tuple(f"test-{i}" for i in range(6))
_PAIRS = (("bridge", "consistency"), ("bridge", "permuted"),
          ("mirror", "plain"), ("consistency", "mirror"))
_CASES = tuple(product(("linked", "fixed"), ("keep", "move")))
_CELLS = {(f, r, a, rev) for f in ("meeting", "room", "review") for r, a in _CASES
          for rev in ((False, True) if f == "review" else (False,))}
_METRICS = (
    "review_pass", "full_pass", "linked_move", "fixed_move", "order_flip",
    "review_accuracy", "one_pass_mean", "one_order_pass",
)
_BOOTSTRAP_SEED = 42


def _collect(source, seeds):
    """Retain binary outcomes, checking the question metadata across all runs."""
    runs, reference = defaultdict(dict), {}
    for path in sorted(Path(source).rglob("predictions.jsonl")):
        for row in _read(path):
            method, seed = row["method"], row["seed"]
            _require(method in _METHODS and type(seed) is int and seed in seeds,
                     "unexpected method or seed")
            uid = row["id"]
            run = runs[method, seed]
            _require(isinstance(uid, str) and uid and uid not in run,
                     "missing or duplicate prediction id")
            _require(row["gold"] in ("A", "B") and row["pred"] in ("A", "B"),
                     "invalid A/B labels")
            _require(isinstance(row["prompt"], str) and row["prompt"]
                     and isinstance(row["group"], str) and row["group"],
                     "missing prompt or group")
            if "logits" in row or "p_a" in row:
                _check_prediction(row, {})
            schedule = row["benchmark"] == "schedule"
            _require((schedule and row["split"] == "test")
                     or (row["benchmark"] == "copa" and row["split"] == "validation"),
                     "expected schedule test or COPA validation")
            keys = ("benchmark", "split", "group", "field", "gold", "prompt")
            if schedule:
                keys += ("pair_id", "family", "rule", "action", "reversed", "changed",
                         "original", "options", "offset_minutes")
                _require(type(row["reversed"]) is bool and type(row["changed"]) is bool,
                         "expected boolean reversed and changed flags")
            question = {k: row[k] for k in keys}
            _require(reference.setdefault(uid, question) == question,
                     "unmatched questions across methods or seeds")
            run[uid] = row["pred"] == row["gold"]

    methods = [m for m in _METHODS if any((m, s) in runs for s in seeds)]
    _require("mirror" in methods, "missing required Mirror run")
    _require(set(runs) == set(product(methods, seeds)), "not all methods have matched seeds")
    _require(all(run.keys() == reference.keys() for run in runs.values()),
             "unmatched prediction coverage")
    return runs, reference, methods


def _validate(reference, expected):
    """Match each original and reversal by meaning, independently of file order."""
    cells, copa = defaultdict(dict), []
    facts, groups, prior = {}, {}, {}
    for uid, q in reference.items():
        if q["benchmark"] == "copa":
            copa.append(uid)
            continue
        pair, family = q["pair_id"], q["family"]
        field, rule, action, rev = q["field"], q["rule"], q["action"], q["reversed"]
        key = field, rule, action, rev
        _require(isinstance(pair, str) and pair and family in _FAMILIES and key in _CELLS,
                 "invalid schedule variant")
        _require(groups.setdefault(q["group"], (pair, family)) == (pair, family),
                 "group spans multiple schedules or wordings")
        panel = cells[pair, family]
        _require(key not in panel, "duplicate cell")
        panel[key] = uid
        options = q["options"]
        _require(isinstance(options, list) and len(options) == 2 and options[0] != options[1]
                 and q["original"] in options, "invalid options")
        expected_change = action == "move" and (
            field == "meeting" or (field == "review" and rule == "linked"))
        value = options["AB".index(q["gold"])]
        _require((value != q["original"]) == q["changed"] == expected_change,
                 "incorrect rule-derived gold")
        original_order = options[::-1] if rev else options
        fact = q["original"], original_order
        _require(facts.setdefault((pair, field), fact) == fact,
                 "inconsistent facts or incomplete A/B reversal")
        prompt = q["prompt"]
        _require(f"A) {options[0]}\nB) {options[1]}\n" in prompt, "prompt options differ")
        state = prompt.splitlines()[0], q["offset_minutes"]
        _require(prior.setdefault(pair, state) == state, "inconsistent starting schedule")

    pairs = sorted(prior)
    _require(len(pairs) == expected and len(groups) == expected * len(_FAMILIES)
             and set(cells) == set(product(pairs, _FAMILIES)),
             "incomplete schedule or wording coverage")
    _require(all(panel.keys() == _CELLS for panel in cells.values()), "incomplete schedule cells")
    _require(len({(facts[p, "meeting"][0], facts[p, "review"][0]) for p in pairs}) == expected,
             "duplicate starting schedule")
    for pair in pairs:
        wording = set()
        for family in _FAMILIES:
            panel = cells[pair, family]
            wording.add(reference[panel["review", "linked", "move", False]]["prompt"])
            for rule, action in _CASES:
                first, second = (reference[panel["review", rule, action, rev]]
                                 for rev in (False, True))
                a, b = first["options"]
                swapped = first["prompt"].replace(f"A) {a}\nB) {b}\n", f"A) {b}\nB) {a}\n")
                _require(second["prompt"] == swapped and first["gold"] != second["gold"],
                         "reversed pair differs beyond the option order")
        _require(len(wording) == len(_FAMILIES), "duplicate wording")
    _require(not copa or (len(copa) == 100 and len({reference[k]["group"] for k in copa}) == 100),
             "expected all 100 COPA validation items")
    return pairs, cells, sorted(copa)


def _score(run, panel):
    original = [run[uid] for key, uid in panel.items() if not key[-1]]
    a, b = [[run[panel["review", r, act, rev]] for r, act in _CASES] for rev in (False, True)]
    # With two verified options, a change in correctness means a semantic flip.
    return dict(
        review_pass=int(all(a) and all(b)), full_pass=int(all(original)),
        linked_move=(a[1] + b[1]) / 2, fixed_move=(a[3] + b[3]) / 2,
        order_flip=sum(x != y for x, y in zip(a, b)) / 4,
        review_accuracy=sum(a + b) / 8, one_pass_mean=sum(original) / 12,
        one_order_pass=(all(a) + all(b)) / 2,
    )


def _mean(rows):
    rows = list(rows)
    return {metric: fmean(r[metric] for r in rows) for metric in _METRICS}


def _bootstrap(columns, draws):
    """Resample the same schedules for every arm and contrast, keeping all seeds together."""
    rng = Random(_BOOTSTRAP_SEED)
    population = list(zip(*columns))
    samples = [[] for _ in columns]
    for _ in range(draws):
        batch = rng.choices(population, k=len(population))
        for column, values in zip(samples, zip(*batch)):
            column.append(fmean(values))
    for sample in samples:
        limits = quantiles(sample, n=40, method="inclusive")
        yield limits[0], limits[-1]


def _infer(values, arms, seeds, draws, benchmark, primary):
    """Values are sorted by the same underlying schedule or COPA item in every run."""
    metrics = _METRICS if benchmark == "schedule" else ("accuracy",)
    vectors, estimates, contrasts = {}, [], []
    for arm in arms:
        for metric in metrics:
            runs = [values[arm["method"], seed, metric] for seed in seeds]
            vectors[arm["method"], metric] = list(map(fmean, zip(*runs)))
        estimates.append((arm, vectors[arm["method"], primary]))
    for method, baseline in _PAIRS:
        if (method, primary) not in vectors or (baseline, primary) not in vectors:
            continue
        for metric in metrics:
            lhs, rhs = vectors[method, metric], vectors[baseline, metric]
            diff = [x - y for x, y in zip(lhs, rhs)]
            main = metric == "review_pass" and (method, baseline) == _PAIRS[0]
            row = dict(benchmark=benchmark, metric=metric, method=method, baseline=baseline,
                       scope="primary" if main else "secondary", units=len(diff),
                       method_score=fmean(lhs), baseline_score=fmean(rhs),
                       difference=fmean(diff), draws=draws, bootstrap_seed=_BOOTSTRAP_SEED)
            for seed in seeds:
                row[f"diff_{seed}"] = (fmean(values[method, seed, metric])
                                       - fmean(values[baseline, seed, metric]))
            contrasts.append(row)
            estimates.append((row, diff))
    intervals = _bootstrap([v for _, v in estimates], draws)
    for (row, _), (lo, hi) in zip(estimates, intervals):
        row.update(ci95_low=lo, ci95_high=hi)
    return contrasts


def _tables(runs, methods, seeds, pairs, cells, copa, draws):
    arms, families, seed_rows, schedules, controls = [], [], [], [], []
    values = {}
    for method in methods:
        all_scores = defaultdict(list)
        for seed in seeds:
            run = runs[method, seed]
            current = []
            family_passes = defaultdict(list)
            for pair in pairs:
                scores = {f: _score(run, cells[pair, f]) for f in _FAMILIES}
                for family, stats in scores.items():
                    all_scores[family].append(stats)
                    family_passes[family].append(stats["review_pass"])
                means = _mean(scores.values())
                current.append(means)
                schedules.append(dict(method=method, seed=seed, pair_id=pair, **means,
                                      **{f: stats["review_pass"] for f, stats in scores.items()}))
            seed_rows.append(dict(method=method, seed=seed, schedules=len(pairs), **_mean(current),
                                  **{f: fmean(family_passes[f]) for f in _FAMILIES}))
            for metric in _METRICS:
                values[method, seed, metric] = [r[metric] for r in current]
            if copa:
                values[method, seed, "accuracy"] = [int(run[uid]) for uid in copa]
        for f in _FAMILIES:
            families.append(dict(method=method, family=f, schedules=len(pairs),
                                 seeds=len(seeds), **_mean(all_scores[f])))
        arms.append(dict(method=method, schedules=len(pairs), seeds=len(seeds),
                         **_mean(r for r in seed_rows if r["method"] == method)))
        if copa:
            by_seed = {f"accuracy_{s}": fmean(values[method, s, "accuracy"]) for s in seeds}
            controls.append(dict(method=method, split="validation", items=len(copa),
                                 seeds=len(seeds), accuracy=fmean(by_seed.values()), **by_seed))
    contrasts = _infer(values, arms, seeds, draws, "schedule", "review_pass")
    tables = dict(summary=arms, families=families, seeds=seed_rows, schedules=schedules,
                  contrasts=contrasts)
    if copa:
        tables["copa"] = controls
        contrasts.extend(_infer(values, controls, seeds, draws, "copa", "accuracy"))
    return tables


def _interval(row, key, signed=False):
    def number(value):
        text = f"{value * 100:+.2f}" if signed else f"{value * 100:.2f}"
        return "0.00" if text in ("-0.00", "+0.00") else text

    return (f"{number(row[key])}  "
            f"[{number(row['ci95_low'])}, {number(row['ci95_high'])}]")


def _label(row):
    return f"{row['method'].title()} − {row['baseline'].title()}"


def _figure(tables, seeds, output, pilot):
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return False

    arms = tables["summary"]
    contrasts = [r for r in tables["contrasts"] if r["metric"] == "review_pass"]
    style = {(r["method"], r["family"]): r["review_pass"] for r in tables["families"]}
    data = [[style[r["method"], f] for f in _FAMILIES] for r in arms]
    n, m = len(arms), len(contrasts)
    height = 2.33 + n * 0.47 + (1.1 + m * 0.44 if m else 0)
    fig = Figure(figsize=(11.6, height), facecolor="white")
    ink, muted, green, blue = "#132d41", "#4f6578", "#006856", "#305f98"

    def label(x, top, text, size=10, color=ink, bold=False):
        fig.text(x, 1 - top / height, text, va="center", fontsize=size, color=color,
                 weight="bold" if bold else "normal")

    label(0.02, 0.24, "Review decisions across wordings and answer orders"
          + ("   /   Pilot" if pilot else ""), 16, bold=True)
    label(0.02, 0.59, f"{arms[0]['schedules']} schedules   ·   Seeds {', '.join(map(str, seeds))}"
          "   ·   A wording passes only if all four review decisions are correct in both orders.",
          10, muted)
    label(0.02, 1.1, "METHOD", 9, muted, True)
    label(0.75, 1.1, "MEAN %   [95% INTERVAL]", 9, muted, True)
    bottom = 1.35 + n * 0.47
    ax = fig.add_axes([0.185, 1 - bottom / height, 0.53, n * 0.47 / height])
    ax.imshow(data, aspect="auto", cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
    ax.set_axis_off()
    for j, family in enumerate(_FAMILIES):
        label(0.205 + 0.53 * j / 6, 1.1, family.upper(), 9, muted, True)
        ax.axvline(j - 0.5, color="white", linewidth=2)
    for i, row in enumerate(arms):
        y = 1.35 + (i + 0.5) * 0.47
        label(0.02, y, row["method"].title(), 11, ink, True)
        label(0.75, y, _interval(row, "review_pass"), 10.5)
        ax.axhline(i - 0.5, color="white", linewidth=2)
        for j, value in enumerate(data[i]):
            ax.text(j, i, f"{value:.1%}", va="center", ha="center", fontsize=10.5,
                    weight="bold", color="white" if value >= 0.66 else "#051522")

    if contrasts:
        label(0.02, bottom + 0.47, "PAIRED DIFFERENCES", 9, muted, True)
        label(0.315, bottom + 0.47, "PERCENTAGE POINTS", 9, muted, True)
        label(0.75, bottom + 0.47, "MEAN   [95% INTERVAL]", 9, muted, True)
        top = bottom + 0.72
        ax = fig.add_axes([0.315, 1 - (top + m * 0.44) / height, 0.395, m * 0.44 / height])
        extent = max(abs(r[k]) * 100 for r in contrasts
                     for k in ("difference", "ci95_low", "ci95_high"))
        span = next(x for x in (1, 2, 4, 6, 10, 16, 20, 30, 40, 60, 80, 100) if x >= extent)
        ticks = [-span, -span / 2, 0, span / 2, span]
        ax.set(xlim=(-1.08 * span, 1.08 * span), ylim=(m - 0.5, -0.5), yticks=[])
        ax.set_xticks(ticks, [f"{x:+g}".replace("-", "−") if x else "0" for x in ticks])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, labelsize=9, colors=muted, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ebef", linewidth=0.8)
        ax.axvline(0, color=muted, linewidth=1.2)
        for i, row in enumerate(contrasts):
            y = top + (i + 0.5) * 0.44
            main = row["scope"] == "primary"
            color = green if main else blue
            label(0.02, y, _label(row), 10.5, green if main else ink, main)
            label(0.75, y, _interval(row, "difference", True), 10, green if main else ink, main)
            low, high = 100 * row["ci95_low"], 100 * row["ci95_high"]
            ax.hlines(i, low, high, color=color, linewidth=2.1)
            ax.vlines([low, high], i - 0.12, i + 0.12, color=color, linewidth=1.4)
            ax.scatter(100 * row["difference"], i, color=color, marker="D" if main else "o",
                       s=62, edgecolors="white", linewidths=0.8, zorder=3)
    label(0.02, height - 0.25, "The primary comparison is Bridge minus Consistency. "
          "Intervals resample schedules jointly across all methods, wordings and fixed seeds.",
          9.5, muted)
    for ext in ("png", "svg"):
        fig.savefig(output / f"robust.{ext}", dpi=230, bbox_inches="tight", pad_inches=0.25)
    return True


def _decision_checks(contrasts):
    """Apply the four predeclared lower-bound tests before rounding for display."""
    rows = {(r["baseline"], r["metric"]): r for r in contrasts
            if r["method"] == "bridge" and r["benchmark"] == "schedule"}
    checks = []
    for baseline, metric, label in (
        ("consistency", "review_pass", "Complete decisions vs Consistency"),
        ("permuted", "review_pass", "Complete decisions vs Permuted"),
        ("consistency", "linked_move", "Required changes vs Consistency"),
        ("consistency", "fixed_move", "Preservation vs Consistency"),
    ):
        row = rows[baseline, metric]
        # An exactly zero paired mean can acquire a residual through style averaging.
        lower = row["ci95_low"]
        strict = metric == "review_pass"
        passed = lower > 1e-12 if strict else lower >= -0.05 - 1e-12
        checks.append(dict(comparison=label, difference=row["difference"], ci95_low=lower,
                           ci95_high=row["ci95_high"], rule="> 0" if strict else "≥ −0.05",
                           passed=passed))
    return checks


def _markdown(tables, seeds, draws, plotted, pilot):
    arms = tables["summary"]
    contrasts = [r for r in tables["contrasts"] if r["metric"] == "review_pass"]
    primary = next((r for r in contrasts if r["scope"] == "primary"), None)
    lines = ["# Review decisions under changes in wording and answer order", ""]
    if pilot:
        lines.extend(["**Pilot subset.** The five-method, three-seed design is incomplete.", ""])
    if primary:
        lines.append(f"**Bridge minus Consistency** was {_interval(primary, 'difference', True)} "
                     "percentage points on the primary measure, with a 95% interval in brackets.")
    else:
        lines.append("The primary comparison requires both Bridge and Consistency.")
    lines.extend([
        "",
        "A wording passes when all four review decisions are correct under both A/B orders. "
        "Each schedule contributes the fraction of its six wordings that pass. "
        "The primary score averages those fractions across schedules and training seeds.", "",
        "[Method scores](summary.csv) · [Wordings](families.csv) · [Seeds](seeds.csv) · "
        "[Schedules](schedules.csv) · [Paired differences](contrasts.csv)", "",
        *(["[![Review scores and paired differences](robust.png)](robust.svg)", ""]
          if plotted else []),
        "## Results by method", "",
        "| Method | Review 8/8 [95% interval] | Original 12/12 | Linked move | Fixed move "
        "| Order flips | Review accuracy | One-pass mean | One-order 4/4 |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
    ])
    for row in arms:
        rates = " | ".join(f"{row[k]:.2%}" for k in _METRICS[1:])
        lines.append(f"| {row['method'].title()} | {_interval(row, 'review_pass')} | {rates} |")
    lines.extend([
        "",
        "The 8/8 column shows percentages. In the seed and schedule tables, the test-0 to "
        "test-5 columns show this same score by wording. Original 12/12 requires every field in "
        "the original option order. The one-pass mean weights those 12 answers equally.",
        "",
        "Linked and fixed moves count correct review answers across both orders. "
        "Order flips count disagreements in the chosen value after swapping A and B. "
        "Lower flip rates are better. Review accuracy averages eight answers. "
        "One-order 4/4 averages the separate pass rates for each order.", "",
    ])
    if contrasts:
        lines.extend(["## Paired differences in percentage points", "",
                      "Positive values favor the first method on the 8/8 measure.", "",
                      "| Comparison | Scope | Mean [95% interval] | "
                      + " | ".join(f"Seed {s}" for s in seeds) + " |",
                      "|:--|:--|--:|" + "--:|" * len(seeds)])
        for row in contrasts:
            values = " | ".join(f"{row[f'diff_{s}'] * 100:+.2f}" for s in seeds)
            lines.append(f"| {_label(row)} | {row['scope']} | "
                         f"{_interval(row, 'difference', True)} | {values} |")
        lines.append("")
    if "decision" in tables:
        checks = tables["decision"]
        outcome = ("All four conditions passed." if all(r["passed"] for r in checks)
                   else "The evidence does not meet the full criteria for a matched teacher gain.")
        lines.extend(["## Is there evidence for the matched teacher signal?", "",
                      f"**{outcome}** All four conditions are required. Differences are Bridge "
                      "minus the named comparison in percentage points. The decision uses the "
                      "unrounded lower bound of the paired 95% interval.", "",
                      "| Comparison | Mean [95% interval] | Required lower bound | Passed |",
                      "|:--|--:|--:|--:|"])
        for row in checks:
            bound = "> 0" if row["rule"] == "> 0" else "≥ −5"
            lines.append(f"| {row['comparison']} | {_interval(row, 'difference', True)} "
                         f"| {bound} | {'Yes' if row['passed'] else 'No'} |")
        lines.append("")
    if "copa" in tables:
        lines.extend(["## COPA validation", "",
                      "The [100-item validation check](copa.csv) measures cause-and-effect choices "
                      "separately from the calendar study.", "",
                      "| Method | Accuracy % [95% interval] |", "|:--|--:|"])
        for row in tables["copa"]:
            lines.append(f"| {row['method'].title()} | {_interval(row, 'accuracy')} |")
        lines.append("")
    lines.extend([
        "## Uncertainty", "",
        f"Each of {draws:,} paired bootstrap draws resamples {arms[0]['schedules']} underlying "
        "schedules with replacement. The draw keeps all six wordings, both answer orders, "
        f"all methods and seeds {', '.join(map(str, seeds))} together. "
        "The 95% percentile intervals condition on those seeds and wordings. "
        "Secondary intervals are unadjusted. CSV rates and differences use fractions.",
        "",
    ])
    if "copa" in tables:
        lines.extend(["COPA intervals resample items independently of the schedule analysis.", ""])
    return "\n".join(lines)


def build_report(source, output, *, seeds=_SEEDS, expected=64, draws=10000):
    """Validate every pair before writing scores or chart files."""
    seeds = tuple(sorted(seeds))
    _require(seeds and len(seeds) == len(set(seeds)) and set(seeds) <= set(_SEEDS),
             "expected distinct study seeds")
    _require(type(draws) is int and draws >= 2, "at least two bootstrap draws required")
    runs, reference, methods = _collect(source, seeds)
    pairs, cells, copa = _validate(reference, expected)
    tables = _tables(runs, methods, seeds, pairs, cells, copa, draws)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pilot = tuple(methods) != _METHODS or seeds != _SEEDS
    if not pilot and len(pairs) == 64 and draws == 10000:
        tables["decision"] = _decision_checks(tables["contrasts"])
    for name, rows in tables.items():
        columns = rows[0].keys() if rows else (
            "benchmark", "metric", "method", "baseline", "scope", "units", "method_score",
            "baseline_score", "difference", "draws", "bootstrap_seed",
            *(f"diff_{s}" for s in seeds), "ci95_low", "ci95_high",
        )
        _write_csv(output / f"{name}.csv", columns, rows)
    plotted = _figure(tables, seeds, output, pilot)
    text = _markdown(tables, seeds, draws, plotted, pilot)
    (output / "report.md").write_text(text, encoding="utf-8")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/robust/results/final"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/robust/report"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=_SEEDS, default=_SEEDS)
    args = parser.parse_args()
    try:
        build_report(args.input, args.output, seeds=args.seeds)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
