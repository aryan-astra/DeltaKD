"""Compare DeltaKD with matched controls using the frozen three-seed design."""

import argparse
import math
from pathlib import Path

from .primary import compare
from .report import _read, _write_csv

_SEEDS = (17, 42, 73)
_BASELINES = {
    "sft": "Answer-only SFT", "distances": "Both distances", "shuffled": "Shuffled signal",
}
_TASKS = {
    ("schedule", "test"): "Custom schedules",
    ("multiwoz", "test"): "Adapted MultiWOZ 2.4",
    ("copa", "validation"): "COPA",
    ("schedule", "validation"): "Custom schedules",
    ("multiwoz", "validation"): "Adapted MultiWOZ 2.4",
}
_COLUMNS = (
    "benchmark", "split", "scope", "metric", "method", "baseline", "groups", "denominator",
    "seeds", "delta", "baseline_score", "difference", "ci95_low", "ci95_high", "draws",
    "bootstrap_seed", *(f"{k}_{s}" for s in _SEEDS for k in ("delta", "baseline", "diff")),
)


def _scope(benchmark, split, baseline):
    if benchmark == "copa":
        return "exploratory_retention"
    if split == "validation":
        return "development"
    if benchmark == "multiwoz":
        return "exploratory_transfer"
    return "primary" if baseline == "sft" else "exploratory_control"


def _contrasts(tables, draws):
    for benchmark, split in _TASKS:
        arms = {s: tables.get((benchmark, split, s), {}) for s in _SEEDS}
        if not any(arms.values()):
            continue
        for baseline in _BASELINES:
            pairs = {s: (arm["delta"], arm[baseline]) for s, arm in arms.items()
                     if "delta" in arm and baseline in arm}
            if len(pairs) != len(_SEEDS):
                missing = ", ".join(str(s) for s in _SEEDS if s not in pairs)
                print(f"Skipping {benchmark} {split}, delta vs {baseline}. "
                      f"Missing pairs for seeds {missing}.")
                continue
            try:
                result = compare(pairs, draws=draws)
            except ValueError as exc:
                raise ValueError(f"{benchmark} {split}, delta vs {baseline}: {exc}") from exc
            # The primary helper calls the second score "sft" even for another comparator.
            result["baseline_score"] = result.pop("sft")
            for seed, (delta, other) in result.pop("by_seed").items():
                result[f"delta_{seed}"] = delta
                result[f"baseline_{seed}"] = other
                result[f"diff_{seed}"] = delta - other
            yield dict(benchmark=benchmark, split=split, method="delta", baseline=baseline,
                       scope=_scope(benchmark, split, baseline),
                       metric="group_accuracy" if benchmark == "schedule" else "accuracy",
                       **result)


def _format(value):
    return "0.00" if abs(value) < 0.005 else f"{value:+.2f}".replace("-", "−")


def _forest(rows, output, development):
    from matplotlib.figure import Figure

    ink, muted, primary, other = "#172d44", "#4c6276", "#00695e", "#3c6097"
    n = len(rows)
    height = 2.85 + n * 0.48
    fig = Figure(figsize=(12.6, height), facecolor="white")
    ax = fig.add_axes([0.405, 1.22 / height, 0.315, n * 0.48 / height])
    label = "Development" if development else "Frozen evaluation"
    fig.text(0.025, 1 - 0.39 / height, f"DeltaKD accuracy differences   /   {label}",
             weight="bold", fontsize=17, color=ink)
    fig.text(0.025, 1 - 0.72 / height,
             "DeltaKD minus each comparator in percentage points. Positive values favor DeltaKD.",
             color=muted, fontsize=11)
    for x, title in ((0.025, "TASK  /  SPLIT"), (0.245, "COMPARATOR"),
                     (0.405, "PAIRED DIFFERENCE"), (0.752, "MEAN   [95% INTERVAL]")):
        fig.text(x, 1 - 1.29 / height, title, fontsize=9, weight="bold", color=muted)

    bound = max(abs(r[k]) * 100 for r in rows for k in ("difference", "ci95_low", "ci95_high"))
    unit = 10 ** math.floor(math.log10(max(1, bound) / 2))
    tick = next(v * unit for v in (1, 2, 2.5, 5, 10) if v * unit >= max(1, bound) / 2)
    ticks = [k * tick for k in (-2, -1, 0, 1, 2)]
    ax.set_xticks(ticks, [f"{t:+g}".replace("-", "−") if t else "0" for t in ticks])
    ax.set(xlim=(-2.12 * tick, 2.12 * tick), ylim=(n - 0.5, -0.5), yticks=[])
    ax.tick_params(axis="x", colors=muted, labelsize=9, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e8ed", linewidth=0.8)
    ax.axvline(0, color="#526778", linewidth=1.2)
    for i, row in enumerate(rows):
        benchmark, split = row["benchmark"], row["split"]
        first = i == 0 or rows[i - 1]["benchmark"] != benchmark
        main = row["scope"] == "primary"
        color = primary if main else other
        y = (1.22 + (n - i - 0.5) * 0.48) / height
        if first:
            ax.axhline(i - 0.5, xmin=-1.21, xmax=1.71, clip_on=False, linewidth=0.9,
                       color="#ccd7df")
            fig.text(0.025, y + 0.065 / height, _TASKS[benchmark, split], color=ink,
                     fontsize=10.5, weight="bold", va="center")
            unit_name = "groups" if benchmark == "schedule" else "items"
            fig.text(0.025, y - 0.12 / height,
                     f"{split.capitalize()}  ·  {row['denominator']:,} {unit_name}",
                     color=muted, fontsize=9, va="center")
        fig.text(0.245, y, _BASELINES[row["baseline"]], color=primary if main else ink,
                 weight="bold" if main else "normal", fontsize=10.5, va="center")
        point, low, high = (row[k] * 100 for k in ("difference", "ci95_low", "ci95_high"))
        ax.hlines(i, low, high, color=color, linewidth=2)
        ax.vlines([low, high], i - 0.12, i + 0.12, color=color, linewidth=1.5)
        ax.scatter(point, i, color=color, marker="D" if main else "o", s=70,
                   edgecolors="white", linewidths=1, zorder=3)
        fig.text(0.752, y, f"{_format(point)}  [{_format(low)}, {_format(high)}]",
                 va="center", fontsize=10.5, color=primary if main else ink,
                 weight="bold" if main else "normal")
    if development:
        note = "Development estimates only. Schedule accuracy requires all 12 answers per group."
    elif any(r["scope"] == "primary" for r in rows):
        note = ("The diamond marks the primary schedule comparison. Other estimates are "
                "exploratory. Each schedule group requires 12 correct answers.")
    else:
        note = "Exploratory estimates only. The primary schedule comparison is unavailable."
    fig.text(0.025, 0.57 / height, note, fontsize=9.4, color=ink)
    fig.text(0.025, 0.29 / height,
             "Paired bootstrap intervals resample schedules, dialogues or COPA items jointly "
             "across fixed seeds 17, 42 and 73. Intervals are unadjusted.",
             fontsize=9.4, color=muted)
    name = "contrasts-development" if development else "contrasts"
    for ext in ("png", "svg"):
        fig.savefig(output / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.24)


def build_contrasts(source, output, draws=10000):
    """Save complete-pair estimates as fractions, plotting percentage points."""
    rows = list(_contrasts(_read(Path(source)), draws))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "contrasts.csv", _COLUMNS, rows)
    for development in (False, True):
        selected = [r for r in rows if (r["scope"] == "development") == development]
        if selected:
            try:
                _forest(selected, output, development)
            except ImportError:
                print("Install the report extra to render figures. The CSV is available.")
                break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/results"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/report"))
    args = parser.parse_args()
    try:
        rows = build_contrasts(args.input, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(rows)} complete comparisons to {args.output / 'contrasts.csv'}")


if __name__ == "__main__":
    main()
