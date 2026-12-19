"""Compare signed rule effects on frozen teacher scores, using training schedules only.

For the choice-order motivation see https://aclanthology.org/2024.findings-naacl.130/
and https://arxiv.org/abs/2309.03882. These contrasts are exploratory, not fitted corrections.
"""

import argparse
import json
from pathlib import Path
from statistics import fmean
from zipfile import BadZipFile

from . import order_probe as probe
from .audit import _require
from .report import _write_csv
from .robust_report import _BOOTSTRAP_SEED, _bootstrap

_ORDERS = ("original_A", "original_B", "mean", "mirrored", "swapped")
_CONTRASTS = ("move", "keep", "interaction")
_RATES = ("positive_move", "positive_keep", "positive_interaction", "linked_move_top",
          "perfect_zero")


def _score(margins, changed):
    """Margins follow the linked keep/move, fixed keep/move order of probe._CELLS."""
    lk, lm, fk, fm = margins
    move, keep = lm - fm, lk - fk
    return dict(linked_keep=lk, linked_move=lm, fixed_keep=fk, fixed_move=fm,
                move=move, keep=keep, interaction=move - keep,
                positive_move=move > 0, positive_keep=keep > 0,
                positive_interaction=move > keep, linked_move_top=lm > max(lk, fk, fm),
                perfect_zero=all((m if c else -m) > 0
                                 for m, c in zip(margins, changed, strict=True)))


def _cases(mirrored, swapped):
    for i in range(0, len(mirrored), 4):
        left, right = mirrored[i:i + 4], swapped[i:i + 4]
        row = left[0]
        key = {k: row[k] for k in ("pair_id", "field", "family")}
        original = row["options"].index(row["original"])
        _require(tuple((q["rule"], q["action"]) for q in left) == probe._CELLS and
                 all(q["options"] == row["options"] and q["original"] == row["original"]
                     and all(q[k] == v for k, v in key.items()) for q in left) and
                 all(q["id"] == r["id"] and q["options"] == r["options"][::-1]
                     for q, r in zip(left, right, strict=True)), "Unmatched training quartet")
        # Group by position within this exact wording, not by which export came first.
        a, b = (right, left) if original else (left, right)
        ma = [q["logits"][1] - q["logits"][0] for q in a]
        mb = [q["logits"][0] - q["logits"][1] for q in b]
        mean = [(x + y) / 2 for x, y in zip(ma, mb)]
        changed = [q["changed"] for q in left]
        runs = (mb, ma) if original else (ma, mb)
        for order, margins in zip(_ORDERS, (ma, mb, mean, *runs), strict=True):
            yield dict(key, order=order, **_score(margins, changed))


def _summarize(cases, draws):
    """Average wordings within schedule before joint resampling across fields and orders."""
    _require(type(draws) is int and draws >= 2, "Need at least two bootstrap draws")
    pairs = sorted({c["pair_id"] for c in cases})
    groups = {}
    for c in cases:
        groups.setdefault((c["field"], c["order"], c["pair_id"]), []).append(c)
    columns = {}
    for field in probe._FIELDS:
        for order in _ORDERS:
            blocks = [groups.get((field, order, pair), []) for pair in pairs]
            _require(all(len(b) == len({c["family"] for c in b}) == 2 for b in blocks),
                     "Expected two distinct wordings for each schedule")
            for metric in _CONTRASTS + _RATES:
                columns[field, order, metric] = [fmean(c[metric] for c in b) for b in blocks]
                if metric in _RATES:
                    columns[field, order, "both_" + metric] = [
                        all(c[metric] for c in b) for b in blocks]
    rows = []
    for key, (lo, hi) in zip(columns, _bootstrap(columns.values(), draws), strict=True):
        field, order, metric = key
        mean = fmean(columns[key])
        n = len(pairs) if metric.startswith("both_") else 2 * len(pairs)
        count = "" if metric in _CONTRASTS else round(n * mean)
        rows.append(dict(field=field, order=order, metric=metric, mean=mean, count=count,
                         total=n, ci95_low=lo, ci95_high=hi))
    return rows


def report(root, draws=10000):
    original, reverse, payload = probe._inputs(root)
    _require((root / "probe/data/swapped.jsonl").read_bytes() == payload,
             "Swapped input differs from exact reversal")
    left, _, first = probe._teacher(root / "robust/results/teacher", original)
    right, _, second = probe._teacher(root / "probe/results/swapped", reverse)
    _require(first["eval_batch"] == second["eval_batch"], "Teacher batch sizes differ")
    cases = list(_cases(left, right))
    stats = _summarize(cases, draws)
    result = dict(
        scope="Exploratory training-only teacher margins", mirrored=first, swapped=second,
        bootstrap=dict(draws=draws, seed=_BOOTSTRAP_SEED, unit="starting schedule",
                       interval="95% paired percentile, fixed training styles"),
        definitions=[
            "Margin = alternative logit minus original logit, in value space.",
            "original_A/B fixes the original value's position. mean averages margins over "
            "positions before scoring. mirrored and swapped are individual exports.",
            "move and keep subtract fixed from linked. interaction subtracts keep from move.",
            "positive_* requires a strictly positive contrast. both_* requires both wordings.",
            "linked_move_top requires linked move strictly above the other three margins. "
            "Only for review this means some per-quartet oracle threshold separates all labels.",
            "perfect_zero requires all four margins strictly on the gold side of zero. Ties fail.",
            "Meeting and room are controls for rule effects. No inference threshold is fitted.",
        ], metrics=stats)
    out = root / "probe/report"
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "interaction_cases.csv", cases[0].keys(), cases)
    _write_csv(out / "interaction.csv", stats[0].keys(), stats)
    path = out / "interaction.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args(argv)
    try:
        report(args.root, args.draws)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
