"""Build local tables and optional figures from DeltaKD prediction files."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from .metrics import paired_bootstrap, summarize

_NAMES = {"schedule": "Schedules", "multiwoz": "MultiWOZ", "copa": "COPA"}
_METHODS = {
    "base": "Untuned", "teacher": "Teacher", "sft": "SFT", "labels": "Change labels",
    "features": "Features", "distances": "Distances", "delta": "DeltaKD",
    "soft": "Soft targets", "shuffled": "Shuffled Δ",
    "worst": "Hardest answer", "focused": "Hardest + Δ",
}
_PAIR_COLUMNS = (
    "benchmark", "split", "seed", "method", "baseline", "primary_metric", "groups",
    "difference", "ci95_low", "ci95_high", "bootstrap_seed", "draws",
)


def _read(source):
    panels = defaultdict(lambda: defaultdict(list))
    for path in sorted(source.rglob("predictions.jsonl")):
        with path.open(encoding="utf-8") as fp:
            for line_no, line in enumerate(fp, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    benchmark, split, seed = row["benchmark"], row["split"], row["seed"]
                    method = row["method"]
                    if benchmark not in _NAMES or type(seed) is not int:
                        raise ValueError("expected a known benchmark and integer seed")
                    for name in (split, method):
                        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
                            raise ValueError(f"invalid split or method {name!r}")
                    panels[benchmark, split, seed][method].append(row)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_no} invalid prediction ({exc})") from exc
    if not panels:
        raise ValueError(f"No predictions found under {source}")
    return panels


def _scores(panels, baseline):
    order = {name: i for i, name in enumerate(_METHODS)}
    for (benchmark, split, seed), runs in sorted(panels.items()):
        summary, pairs = [], {}
        for method in sorted(runs, key=lambda m: (order.get(m, len(order)), m)):
            rows = runs[method]
            try:
                summary.append({"method": method, "seed": seed, **summarize(rows)})
                if method == baseline or baseline not in runs:
                    continue
                result = paired_bootstrap(rows, runs[baseline])
            except ValueError as exc:
                raise ValueError(f"{benchmark}/{split} seed {seed}, {method}: {exc}") from exc
            low, high = result.pop("ci95")
            pairs[method] = dict(
                benchmark=benchmark, split=split, seed=seed, method=method, baseline=baseline,
                ci95_low=low, ci95_high=high, bootstrap_seed=result.pop("seed"), **result,
            )
        yield summary, pairs


def _write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def _figure(rows, title, path):
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return False

    schedule = rows[0]["benchmark"] == "schedule"
    panels = [("primary", "Complete groups" if schedule else "Accuracy", "#126658")]
    if rows[0]["benchmark"] != "copa":
        panels.extend([
            ("missed_edit_rate", "Missed edits", "#a4491a"),
            ("unintended_change_rate", "Unintended edits", "#704498"),
        ])
    ink, gray = "#152f42", "#506476"
    count = len(rows)
    width, height = (11 if len(panels) > 1 else 7), 1.8 + count * 0.42
    figure = Figure(figsize=(width, height), facecolor="white")
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    figure.subplots_adjust(left=1.7 / width, right=0.99, bottom=0.38 / height,
                           top=1 - 1.34 / height, wspace=0.08)
    figure.text(0.02, 1 - 0.33 / height, title, fontsize=15, color=ink, weight="bold")
    note = "Higher accuracy is better." if not schedule else "Every field must pass in a group."
    if len(panels) > 1:
        note += "   Lower error rates are better."
    sizes = {(r["groups"], r["n"]) for r in rows}
    if len(sizes) == 1:
        groups, n = next(iter(sizes))
        note = f"{groups:,} groups  /  {n:,} questions     " + note
    figure.text(0.02, 1 - 0.63 / height, note, fontsize=10, color=gray)
    for i, (ax, (key, heading, color)) in enumerate(zip(axes, panels)):
        ax.set_title(heading, loc="left", color=color, fontsize=11, weight="bold", pad=8)
        ax.set(xlim=(0, 1.36), ylim=(count - 0.5, -0.5))
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, colors=gray, labelsize=9)
        ax.spines[:].set_visible(False)
        for y, row in enumerate(rows):
            value = row[key]
            if i == 0:
                name = _METHODS.get(row["method"], row["method"])
                ax.text(-0.05, y, name, ha="right", va="center", color=ink, fontsize=10)
            ax.barh(y, 1, height=0.43, color="#eaf0f4")
            if value is not None:
                ax.barh(y, value, height=0.43, color=color)
            ax.text(1.33, y, _pct(value), va="center", ha="right", color=ink, fontsize=10)
    for ext in ("svg", "png"):
        figure.savefig(path.parent / f"{path.name}.{ext}", dpi=240, bbox_inches="tight", pad_inches=0.2)
    return True


def build_report(source, output, baseline="sft"):
    """Keep every split and training seed separate, even for repeated examples."""
    sections = list(_scores(_read(Path(source)), baseline))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = [dict(r, field_accuracy=json.dumps(r["field_accuracy"], sort_keys=True))
               for rows, _ in sections for r in rows]
    _write_csv(output / "summary.csv", summary[0].keys(), summary)
    _write_csv(output / "paired.csv", _PAIR_COLUMNS,
               (p for _, pairs in sections for p in pairs.values()))
    lines = [
        "# DeltaKD evaluation", "",
        "[Scores](summary.csv) · [Paired comparisons](paired.csv)", "",
        "A schedule group passes only when all 12 answers are correct. "
        "MultiWOZ and COPA use individual question accuracy.", "",
        f"Each difference is the primary score minus **{baseline}** in percentage points. "
        "The 95% intervals resample matched groups 2,000 times within one seed. "
        "They do not measure variation across training runs. CSV scores use fractions.", "",
        "Missed edits use fields that should change. Unintended edits use fields that "
        "should stay fixed. Invalid answers count as errors. A dash means unavailable.", "",
    ]
    for rows, pairs in sections:
        first = rows[0]
        bench, split, seed = first["benchmark"], first["split"], first["seed"]
        title = f"{_NAMES[bench]}  /  {split}  /  seed {seed}"
        stem = f"{bench}-{split}-{seed}"
        lines.extend([f"## {title}", ""])
        if _figure(rows, title, output / stem):
            lines.extend([f"[![{title}]({stem}.png)]({stem}.svg)", ""])
        lines.extend([
            "| Method | Groups | Questions | Primary | Accuracy | Missed | Unintended | "
            "Invalid | Difference [95% CI] |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
        ])
        for row in rows:
            pair = pairs.get(row["method"])
            diff = "—"
            if pair:
                diff = (f"{pair['difference'] * 100:+.1f} "
                        f"[{pair['ci95_low'] * 100:+.1f}, {pair['ci95_high'] * 100:+.1f}]")
            lines.append(
                f"| {row['method']} | {row['groups']} | {row['n']} | **{_pct(row['primary'])}** "
                f"| {_pct(row['accuracy'])} | {_pct(row['missed_edit_rate'])} "
                f"| {_pct(row['unintended_change_rate'])} | {row['invalid']} | {diff} |"
            )
        lines.append("")
    report = output / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", default="sft")
    args = parser.parse_args()
    try:
        print(build_report(args.input, args.output, args.baseline))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
