"""Offline transfer check for paired keep/change decisions on SGD-X descriptions."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
from statistics import fmean

from .audit import _read, _require
from .freeze import _load, _sha
from .report import _write_csv
from .robust_audit import METHODS
from .robust_report import _BOOTSTRAP_SEED, _bootstrap
from .schema_transfer import SOURCE
from .transfer_report import ARMS, _collect as _verified_transfer_runs


INPUT_SHA256 = "65f7f666ff3fba1b3cb021d4ccc3a4d15ee1231a563c24d595d10c9d8fc5af5c"
_STYLES = ("v1", "v5")
_ACTIONS = ("keep", "change")
_VARIANTS = tuple(product(_STYLES, _ACTIONS, (0, 1)))
_METRICS = ("complete_accuracy", "accuracy", "keep_accuracy", "change_accuracy",
            "order_flip", "wording_flip")
_CONTRASTS = (
    ("bridge", "consistency"), ("bridge", "permuted"), ("consistency", "permuted"),
    ("consistency", "mirror"), ("mirror", "plain"), *((m, "base") for m in METHODS),
)
_NAMES = {m: m.title() for m in METHODS} | {"base": "Untuned"}


def _check_group(panel):
    _require(panel.keys() == set(_VARIANTS), "Expected all eight action, style and order variants")
    _require(len({(r["service"], r["intent"], r["turn"]) for r in panel.values()}) == 1,
             "Mixed services or turns within a dialogue")
    fields = {}
    for action in _ACTIONS:
        slots = {panel[s, action, i]["field"] for s in _STYLES for i in (0, 1)}
        _require(len(slots) == 1, "Field changed between variants")
        fields[action] = slots.pop()
        for style in _STYLES:
            a, b = panel[style, action, 0], panel[style, action, 1]
            _require(a["description"] == b["description"]
                     and a["prompt"].rsplit("\n", 3)[0] == b["prompt"].rsplit("\n", 3)[0],
                     "Option reversal also changed the question")
        left, right = panel["v1", action, 0], panel["v5", action, 0]
        _require(left["description"] != right["description"]
                 and left["prompt"] != right["prompt"], "Missing distinct schema wordings")
    _require(fields["keep"] != fields["change"], "The two actions must target different fields")
    first = panel["v1", "keep", 0]
    return first["service"], first["intent"], fields["keep"], fields["change"]


def _dataset(path, sha256):
    _require(re.fullmatch("[0-9a-fA-F]{64}", sha256) and _sha(path) == sha256.lower(),
             "Schema input bytes differ from the supplied SHA-256")
    rows = _read(path)
    groups, ids = defaultdict(dict), set()
    for row in rows:
        _require(all(isinstance(row[k], str) and row[k].strip()
                     for k in ("id", "group", "service", "field", "intent", "matched_pair",
                               "description", "prompt"))
                 and type(row["turn"]) is int and row["turn"] >= 0,
                 "Invalid schema metadata")
        _require(row["benchmark"] == "schema" and row["split"] == "test"
                 and row["id"] not in ids, "Unexpected benchmark, split or repeated ID")
        ids.add(row["id"])
        panel = groups[row["group"]]
        key = row["style"], row["action"], row["order"]
        _require(type(row["order"]) is int and key in _VARIANTS and key not in panel,
                 "Invalid or duplicate schema variant")
        actions = list(_ACTIONS if row["order"] == 0 else _ACTIONS[::-1])
        suffix = f"\nA) {actions[0]}\nB) {actions[1]}\nWhich is correct? Answer A or B only."
        _require(row["options"] == actions and row["gold"] == "AB"[actions.index(row["action"])]
                 and row["prompt"].endswith("\n" + row["description"] + suffix),
                 "Invalid options, order or gold label")
        panel[key] = row

    blocks, fields, questions = defaultdict(list), {}, {}
    for group, panel in sorted(groups.items()):
        fields[group] = _check_group(panel)
        tags = {r["matched_pair"] for r in panel.values()}
        _require(len(tags) == 1, "Dialogue assigned to different blocks")
        tag = tags.pop()
        blocks[tag].append(group)
        questions[group] = tuple(panel[k]["id"] for k in _VARIANTS)
    for members in blocks.values():
        _require(len(members) == 2, "Missing matched dialogue")
        service, intent, keep, change = fields[members[0]]
        _require(fields[members[1]] == (service, intent, change, keep),
                 "Matched dialogues do not reverse the field roles")

    sidecar = path.with_suffix(".meta.json")
    counts = dict(eligible_dialogues=None, source_dialogues=None,
                  numeric_cue_accuracy=None, numeric_cue_complete_accuracy=None)
    if sidecar.is_file():
        info = _load(sidecar)
        _require(info["groups"] == len(groups) and info["items"] == len(rows)
                 and info["sha256"] == sha256.lower() and info["split"] == "test"
                 and info["matched_pairs"] == len(blocks)
                 and info["source_dialogues"] >= info["eligible_dialogues"] >= len(groups),
                 "Schema converter metadata disagrees")
        counts.update(eligible_dialogues=info["eligible_dialogues"],
                      source_dialogues=info["source_dialogues"])
        if "numeric_cue" in info:
            cue = info["numeric_cue"]
            complete, correct = cue["complete_groups"], cue["correct_items"]
            _require(type(complete) is int and 0 <= complete <= len(groups)
                     and type(correct) is int and 8 * complete <= correct <= len(rows)
                     and correct % 4 == 0, "Invalid numeric cue counts")
            counts.update(numeric_cue_complete_accuracy=complete / len(groups),
                          numeric_cue_accuracy=correct / len(rows))
    canonical = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return (canonical, [], rows), questions, dict(sorted(blocks.items())), counts


def _runs(results, frozen, dataset):
    # The schema and Balanced COPA studies share the 15-adapter inventory,
    # unadapted model, batch size, input checks and A/B decision rule.
    provenance = {}
    for path in results.rglob("manifest.json"):
        meta = _load(path)
        cfg = meta["config"]
        method, seed = cfg["method"], cfg["seed"]
        valid = (path.parent == results / "untuned_schema" if method == "base"
                 else path.parent.is_relative_to(results / "trained_schema"))
        _require(valid and not meta.get("params_trained") and "teacher_cache_s" not in meta,
                 "Unexpected run location or training output")
        provenance[method, seed] = dict(
            model=meta["model"], revision=meta["revision"], eval_batch=cfg["eval_batch"],
            input_fingerprint=meta["hash"], adapter_sha256=meta.get("adapter_sha256"),
            predictions_sha256=_sha(path.with_name("predictions.jsonl")),
            manifest_sha256=_sha(path),
        )
    return _verified_transfer_runs(results, frozen, dataset), provenance


def _variants(hits):
    # Order within each wording is keep 0, keep 1, change 0, change 1.
    # Correctness differs across orders iff the selected meaning changes.
    keep0, keep1, change0, change1 = hits
    return dict(complete_accuracy=int(all(hits)), accuracy=fmean(hits),
                keep_accuracy=(keep0 + keep1) / 2, change_accuracy=(change0 + change1) / 2,
                order_flip=((keep0 != keep1) + (change0 != change1)) / 2)


def _score(hits):
    a, b = _variants(hits[:4]), _variants(hits[4:])
    scores = {k: (a[k] + b[k]) / 2 for k in a}
    scores["complete_accuracy"] = int(all(hits))
    scores["wording_flip"] = fmean(x != y for x, y in zip(hits[:4], hits[4:], strict=True))
    return scores, a, b


def _average(rows, keys):
    return {key: fmean(row[key] for row in rows) for key in keys}


def _tables(runs, provenance, questions, blocks, draws):
    cases, seed_rows, summary, styles = [], [], [], []
    vectors, seed_means = {}, {}
    count = len(questions)
    for method, seeds in ARMS.items():
        by_style = defaultdict(list)
        by_group = defaultdict(list)
        for seed in seeds:
            run = runs[method, seed]
            results = []
            for block, members in blocks.items():
                for group in members:
                    hits = [run[uid] for uid in questions[group]]
                    score, v1, v5 = _score(hits)
                    results.append(score)
                    by_group[group].append(score)
                    by_style["v1"].append(v1)
                    by_style["v5"].append(v5)
                    cells = {f"{s}_{a}_{i}": h
                             for (s, a, i), h in zip(_VARIANTS, hits, strict=True)}
                    cases.append(dict(method=method, seed=seed, group=group, block=block,
                                      **score, **cells))
            means = _average(results, _METRICS)
            seed_means[method, seed] = means
            seed_rows.append(dict(method=method, seed=seed, **means, dialogues=count,
                                  complete=sum(r["complete_accuracy"] for r in results),
                                  items=len(run), correct=sum(run.values()),
                                  **provenance[method, seed]))
        for style, rows in by_style.items():
            styles.append(dict(method=method, style=style, dialogues=count,
                               seeds=len(seeds), **_average(rows, rows[0])))
        # Average within dialogue and then within the balanced block. All
        # blocks have the same size. Base contributes one fixed run throughout.
        for metric in _METRICS:
            vectors[method, metric] = [
                fmean(r[metric] for group in members for r in by_group[group])
                for members in blocks.values()
            ]
        summary.append(dict(method=method,
                            **{k: fmean(vectors[method, k]) for k in _METRICS},
                            seeds=len(seeds), dialogues=count, blocks=len(blocks), items=8 * count))

    contrasts = []
    estimates = [(r, vectors[r["method"], "complete_accuracy"]) for r in summary]
    for method, baseline in _CONTRASTS:
        for metric in _METRICS:
            left, right = vectors[method, metric], vectors[baseline, metric]
            difference = [a - b for a, b in zip(left, right, strict=True)]
            row = dict(method=method, baseline=baseline, metric=metric,
                       difference=fmean(difference), dialogues=count, blocks=len(blocks),
                       draws=draws, bootstrap_seed=_BOOTSTRAP_SEED)
            for seed in ARMS[method]:
                reference = 42 if baseline == "base" else seed
                row[f"diff_{seed}"] = (seed_means[method, seed][metric]
                                       - seed_means[baseline, reference][metric])
            contrasts.append(row)
            estimates.append((row, difference))
    intervals = _bootstrap([values for _, values in estimates], draws)
    for (row, _), (lo, hi) in zip(estimates, intervals, strict=True):
        row.update(ci95_low=lo, ci95_high=hi)
    return dict(summary=summary, seeds=seed_rows, styles=styles, cases=cases, contrasts=contrasts)


def _percent(row, key):
    return (f"{100 * row[key]:.1f}  "
            f"[{100 * row['ci95_low']:.1f}, {100 * row['ci95_high']:.1f}]")


def _points(row):
    def sign(value):
        return "0.00" if abs(value) < 0.00005 else f"{value * 100:+.2f}".replace("-", "−")

    return f"{sign(row['difference'])}  [{sign(row['ci95_low'])}, {sign(row['ci95_high'])}]"


def _label(row):
    return f"{_NAMES[row['method']]} − {_NAMES[row['baseline']]}"


def _complete(tables):
    return [r for r in tables["contrasts"] if r["metric"] == "complete_accuracy"]


def _figure(tables, output):
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return False

    fig = Figure(figsize=(12, 8.1), facecolor="white")
    ink, muted, teal, blue = "#142d43", "#4e6376", "#006856", "#355d97"

    def text(x, y, value, size=10, color=ink, bold=False):
        fig.text(x, y, value, fontsize=size, color=color, va="center",
                 weight="bold" if bold else "normal")

    def panel(x, bottom, width, height, n, limits, ticks):
        ax = fig.add_axes([x, bottom, width, height])
        ax.set(xlim=limits, ylim=(n - 0.5, -0.5), yticks=[])
        ax.set_xticks(ticks, [f"{t:g}".replace("-", "−") for t in ticks])
        ax.tick_params(axis="x", colors=muted, labelsize=9, length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde6ed", linewidth=0.8)
        ax.spines[:].set_visible(False)
        return ax

    def point(ax, i, row, key, color):
        lo, hi = 100 * row["ci95_low"], 100 * row["ci95_high"]
        ax.hlines(i, lo, hi, color=color, linewidth=2.1)
        ax.vlines([lo, hi], i - 0.12, i + 0.12, color=color, linewidth=1.3)
        ax.scatter(100 * row[key], i, color=color, s=56, edgecolors="white", zorder=3)

    arms = tables["summary"]
    text(0.02, 0.963, "Keeping or changing a field in a dialogue", 17, bold=True)
    text(0.02, 0.911, f"Exploratory SGD-X transfer check   /   {arms[0]['dialogues']} dialogues"
         "   /   Passing requires both decisions under two descriptions and both answer orders.",
         10.5, muted)
    for x, title in ((0.02, "METHOD"), (0.18, "ALL 8 CORRECT (%)"), (0.47, "MEAN %  [95% CI]"),
                     (0.70, "KEEP"), (0.80, "CHANGE"), (0.91, "FLIPS")):
        text(x, 0.842, title, 9.5, muted, True)
    ax = panel(0.18, 0.514, 0.26, 0.30, len(arms), (-3, 103), [0, 25, 50, 75, 100])
    for i, row in enumerate(arms):
        y = 0.814 - (i + 0.5) * 0.30 / len(arms)
        text(0.02, y, _NAMES[row["method"]], 11, bold=True)
        point(ax, i, row, "complete_accuracy", blue)
        text(0.47, y, _percent(row, "complete_accuracy"), 10.5)
        for x, metric in ((0.70, "keep_accuracy"), (0.80, "change_accuracy"), (0.91, "order_flip")):
            text(x, y, f"{row[metric]:.1%}", 10.5)

    contrasts = [r for r in _complete(tables) if r["method"] in ("bridge", "consistency")
                 and r["baseline"] in ("consistency", "permuted", "base")]
    text(0.02, 0.416, "Differences in complete dialogue accuracy", 13, bold=True)
    text(0.72, 0.416, "PERCENTAGE POINTS  [95% CI]", 9.5, muted, True)
    bound = max(abs(r[k]) * 100 for r in contrasts for k in ("difference", "ci95_low", "ci95_high"))
    span = next(x for x in (1, 2, 4, 6, 10, 16, 20, 30, 40, 60, 80, 100) if x >= bound)
    ax = panel(0.29, 0.152, 0.39, 0.228, len(contrasts), (-span * 1.07, span * 1.07),
               [-span, -span / 2, 0, span / 2, span])
    ax.axvline(0, color=muted, linewidth=1.2)
    for i, row in enumerate(contrasts):
        y = 0.38 - (i + 0.5) * 0.228 / len(contrasts)
        text(0.02, y, _label(row), 10.5)
        point(ax, i, row, "difference", teal)
        text(0.72, y, _points(row), 10.5, teal, True)
    text(0.02, 0.069, "Keep and change show individual accuracy. Flips count decisions that "
         "change meaning when A and B switch positions.", 9.6, muted)
    text(0.02, 0.027, f"Intervals resample {arms[0]['blocks']} matched dialogue pairs. "
         "Adapter scores average seeds 17, 42 and 73. The untuned model runs once.", 9.6, muted)
    for ext in ("png", "svg"):
        fig.savefig(output / f"schema.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.23)
    return True


def _markdown(tables, sha256, plotted):
    arms = tables["summary"]
    n, blocks = arms[0]["dialogues"], arms[0]["blocks"]
    contrasts = _complete(tables)
    eligible = arms[0]["eligible_dialogues"]
    selection = (f"Of {eligible:,} eligible dialogues, this analysis includes {n}" if eligible
                 else f"This analysis includes {n} dialogues")
    baseline = []
    if arms[0]["numeric_cue_accuracy"] is not None:
        baseline = [
            "## Simple comparison rule", "",
            "The converter predicts change if the user request and previous field value "
            "both contain or both lack a digit or an English number word from zero to nine. "
            "Otherwise it predicts keep. On this sample that rule gets "
            f"**{arms[0]['numeric_cue_complete_accuracy']:.2%}** of dialogues completely correct "
            f"and **{arms[0]['numeric_cue_accuracy']:.2%}** of individual answers correct.", "",
        ]
    lines = [
        "# Keep or change a field in a dialogue", "",
        f"{selection} in {blocks} "
        f"matched pairs, with {8*n:,} questions per model run. Each dialogue contains a field "
        "to keep and a field to change. Each field appears under two schema descriptions "
        "and both answer orders.", "",
        "A dialogue passes only if **all eight answers are correct**. This exploratory A/B task "
        "measures operation selection. It does not test generation of new field values or "
        "score an entire dialogue state.", "",
        "[Summary](summary.csv) · [Seed scores](seeds.csv) · [Schema versions](styles.csv) · "
        "[Dialogue scores](cases.csv) · [Paired comparisons](contrasts.csv)", "",
        *(["[![Complete dialogue scores and paired differences](schema.png)](schema.svg)", ""]
          if plotted else []),
        "## Scores", "",
        "| Method | All 8 correct, % [95% CI] | Individual | Keep | Change | Order flips "
        "| Wording flips |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for r in arms:
        lines.append(f"| {_NAMES[r['method']]} | {_percent(r, 'complete_accuracy')} "
                     f"| {r['accuracy']:.2%} | {r['keep_accuracy']:.2%} "
                     f"| {r['change_accuracy']:.2%} "
                     f"| {r['order_flip']:.2%} | {r['wording_flip']:.2%} |")
    lines.extend([
        "",
        "Keep and change are item accuracies for the respective actions. A flip counts a change "
        "in the selected meaning when only the answer order or the description changes. "
        "Lower flip rates mean more consistent choices. A consistently wrong answer can still "
        "have a zero flip rate.", "",
        *baseline,
        "## Paired differences in complete dialogue accuracy", "",
        "| Comparison | Percentage points [95% CI] |", "|:--|--:|",
        *(f"| {_label(r)} | {_points(r)} |" for r in contrasts), "",
        "Each adapted score averages three frozen calendar adapters trained with seeds 17, 42 "
        "and 73. Each comparison with the untuned student uses the same single Qwen3-0.6B run "
        "at seed 42.", "",
        f"The {contrasts[0]['draws']:,} paired bootstrap draws use seed {_BOOTSTRAP_SEED}. "
        "Each draw resamples matched pairs of dialogues with replacement. Within a pair, "
        "the two dialogues use the same service and fields with opposite actions. All "
        "methods, fixed seeds and wordings stay together. The 95% percentile intervals "
        "are conditional on those choices and unadjusted for multiple comparisons.", "",
        "The CSVs report fractions. In the style table, a complete dialogue requires four "
        "correct answers for that wording. In the case table, each variant column records "
        "correctness (1 or 0). Order 0 lists keep first and order 1 lists change first.", "",
        "## Data and verification", "",
        "Adapted from [SGD by Rastogi et al.](https://arxiv.org/abs/1909.05855) "
        "and [SGD-X by Lee et al.](https://arxiv.org/abs/2110.06800). The diagnostic selects turns "
        "and renders two field decisions using v1 and v5 descriptions with both option orders. "
        "The dialogue wording stays fixed while field descriptions vary. User turns are "
        "human paraphrases of simulated outlines. Explicit edits can be easy to identify "
        "from value types alone. This does not test indirect scheduling dependencies.", "",
        f"See the [source and licensing terms]({SOURCE}#license) "
        "and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).", "",
        f"Input SHA-256 `{sha256}`", "",
    ])
    return "\n".join(lines)


def build_report(root=Path("artifacts/schema"), *, sha256=None, frozen=None, output=None,
                 draws=10000):
    _require(type(draws) is int and draws >= 2, "Expected at least two bootstrap draws")
    sha256 = INPUT_SHA256 if sha256 is None else sha256.lower()
    _require(sha256 == INPUT_SHA256, "Schema input bytes must match the pinned digest")
    root = Path(root)
    output = Path(output) if output else root / "report"
    frozen = Path(frozen) if frozen else root.parent / "robust" / "report" / "frozen.json"
    dataset, questions, blocks, counts = _dataset(root / "data" / "heldout.jsonl", sha256)
    runs, provenance = _runs(root / "results", frozen, dataset)
    tables = _tables(runs, provenance, questions, blocks, draws)
    for row in tables["summary"]:
        row.update(counts, input_sha256=sha256.lower())
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        _write_csv(output / f"{name}.csv", rows[0].keys(), rows)
    chart = _figure(tables, output)
    (output / "report.md").write_text(_markdown(tables, sha256.lower(), chart), encoding="utf8")
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/schema"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sha256", default=INPUT_SHA256, help="Frozen SHA-256 of heldout.jsonl")
    args = parser.parse_args(argv)
    try:
        tables = build_report(args.root, sha256=args.sha256, frozen=args.frozen, output=args.output)
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    row = tables["summary"][0]
    print(f"Verified {len(tables['seeds'])} runs, {row['dialogues']} dialogues, "
          f"{row['blocks']} matched pairs, {row['items']} questions per run")
    print((args.output or args.root / "report") / "report.md")


if __name__ == "__main__":
    main()
