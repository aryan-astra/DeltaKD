"""Summarize teacher feature distances from a single schedule run."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, quantiles

_FIELDS = ("review", "meeting", "room")


def _groups(source):
    groups = defaultdict(dict)
    with source.open(encoding="utf-8-sig") as fp:
        for line_no, line in enumerate(fp, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key, field = row["group"], row["field"]
                if not isinstance(key, str) or not key.strip() or field not in _FIELDS:
                    raise ValueError("invalid schedule group or field")
                if field in groups[key]:
                    raise ValueError(f"duplicate field {field} in {key}")
                linked, fixed, delta = (row[k] for k in ("linked", "fixed", "delta"))
                if not all(type(x) in (float, int) and math.isfinite(x)
                           for x in (linked, fixed, delta)):
                    raise ValueError("expected finite numeric signals")
                # Allow small FP32 rounding errors at the bounds of cosine distance.
                if not all(-1e-6 <= x <= 2 + 1e-6 for x in (linked, fixed)):
                    raise ValueError("cosine distance out of range")
                if not math.isclose(delta, linked - fixed, abs_tol=2e-7):
                    raise ValueError("delta disagrees with linked minus fixed")
                groups[key][field] = row
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{source}:{line_no} invalid signal ({exc})") from exc
    if not groups:
        raise ValueError("No teacher signals found")
    for key, group in groups.items():
        missing = sorted(set(_FIELDS) - group.keys())
        if missing:
            raise ValueError(f"{key} missing {', '.join(missing)}")
    return groups.values()


def _stats(values):
    n = len(values)
    q1, mid, q3 = quantiles(values, n=4, method="inclusive") if n > 1 else values * 3
    return dict(groups=n, mean=fmean(values), q1=q1, median=mid, q3=q3,
                positive_fraction=sum(v > 0 for v in values) / n,
                zero_fraction=values.count(0) / n,
                negative_fraction=sum(v < 0 for v in values) / n)


def summarize_signals(source):
    """Field statistics describe signed gaps. Pair statistics use within-group differences."""
    groups = _groups(Path(source))
    fields = []
    for field in _FIELDS:
        rows = [group[field] for group in groups]
        fields.append(dict(
            field=field,
            linked_median=median(r["linked"] for r in rows),
            fixed_median=median(r["fixed"] for r in rows),
            **_stats([r["delta"] for r in rows]),
        ))
    pairs = []
    for other in ("room", "meeting"):
        differences = [g["review"]["delta"] - g[other]["delta"] for g in groups]
        pairs.append(dict(comparison=f"review - {other}", **_stats(differences)))
    return fields, pairs


def _plot(output, fields, pairs):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 5.1), facecolor="white")
    ax = fig.add_axes((0.43, 0.22, 0.33, 0.50))
    ink, gray, green, purple = "#152f42", "#506476", "#126658", "#704498"
    fig.text(.03, .90, "Teacher sensitivity to moving the meeting", color=ink,
             fontsize=17, weight="bold")
    fig.text(.03, .83, f"{fields[0]['groups']:,} matched schedules   /   "
             "Movement is the cosine distance between keep and move. "
             "The signed gap is linked movement minus fixed movement.",
             color=gray, fontsize=10)
    ax.set_ylim(5.5, -0.5)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=gray, length=0, labelsize=9)
    ax.locator_params(axis="x", nbins=5)
    ax.axvline(0, color="#a1b0bd", linewidth=1)
    ax.axhline(2.5, color="#d2dfe6", linewidth=1)
    transform = ax.get_yaxis_transform()

    def label(x, y, text, heading=False, left=False):
        ax.text(x, y, text, transform=transform, va="center", ha="left" if left else "right",
                fontsize=10, weight="bold" if heading else "normal", color=gray if heading else ink)

    label(-1.21, -0.85, "Field", True, True)
    label(-.46, -0.85, "Linked¹", True)
    label(-.14, -0.85, "Fixed¹", True)
    label(0, -.85, "Signed gap", True, True)
    label(1.29, -.85, "Median", True)
    label(1.60, -.85, "Positive", True)
    label(-1.21, 3, "Within each schedule", True, True)
    label(0, 3, "Difference in signed gaps", True, True)
    for y, row in zip((0, 1, 2, 4, 5), fields + pairs):
        field = row.get("field")
        if field:
            label(-.46, y, f"{row['linked_median']:.5f}")
            label(-.14, y, f"{row['fixed_median']:.5f}")
        label(-1.21, y, (field or row["comparison"]).capitalize().replace(" - ", " − "),
              left=True)
        color = green if field else purple
        ax.hlines(y, row["q1"], row["q3"], colors=color, linewidth=4)
        ax.plot(row["median"], y, "o", color=color, markeredgecolor="white", markersize=9)
        label(1.29, y, f"{row['median']:+.5f}")
        label(1.60, y, f"{row['positive_fraction']:.1%}")
    fig.text(.03, .08, "¹ Median movement under each rule. Dots show medians of paired "
             "differences. Lines span the middle 50% of schedules.", color=gray, fontsize=10)
    fig.text(.03, .03, "Positive gives the share of schedules above zero. "
             "The chart uses every schedule regardless of answer correctness.",
             color=gray, fontsize=10)
    for ext in ("svg", "png"):
        fig.savefig(output / f"teacher-signals.{ext}", dpi=180, bbox_inches="tight", pad_inches=.2)


def build_report(source, output):
    fields, pairs = summarize_signals(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("teacher-fields", fields), ("teacher-paired", pairs)):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    _plot(output, fields, pairs)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(build_report(args.input, args.output))
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
