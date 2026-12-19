"""Offline shortcut checks for the fresh schedule study and the prior paired pilot."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


_ROOT = Path("artifacts/robust")


def _read(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"Empty dataset: {path.name}")
    return rows


def _prior_choice(prompt):
    """Use only the displayed text. The length cutoff was found after the pilot."""
    facts, policy, request, query, left, right, _ = prompt.splitlines()
    meeting = re.search(r"Meeting at (\d+:\d+)", facts)[1]
    requested = re.search(r"\d+:\d+", request)[0]
    if "meeting" in query:
        value = requested
    elif "room" in query:
        value = re.search(r"Room (\w+)", facts)[1]
    else:
        value = re.search(r"Review at (\d+:\d+)", facts)[1]
        if requested != meeting and len(policy) <= 74:
            return "B" if value in left else "A"
    return "A" if value in left else "B"


def prior_post_hoc(rows):
    """Keep the fitted 74-character diagnostic separate from the new study."""
    outcomes = defaultdict(list)
    families = defaultdict(list)
    for row in rows:
        correct = _prior_choice(row["prompt"]) == row["gold"]
        outcomes[row["pair_id"]].append(correct)
        families[row["family"]].append(correct)
    if set(families) != {"test-0", "test-1"} or any(len(v) != 24 for v in outcomes.values()):
        raise ValueError("Expected two complete prior wordings per schedule")
    return {
        "note": "Post hoc on the prior paired pilot only. Treat policy length <= 74 as linked.",
        "questions": len(rows),
        "correct": sum(map(sum, outcomes.values())),
        "pairs": len(outcomes),
        "pairs_correct": sum(map(all, outcomes.values())),
        "by_family": {k: {"n": len(v), "accuracy": fmean(v)} for k, v in sorted(families.items())},
    }


def _policy(row):
    # Only the policy line states an interval in minutes. Requests may come first.
    lines = row["prompt"].splitlines()[1:3]
    policies = [line for line in lines if "minutes" in line.lower()]
    if len(policies) != 1:
        raise ValueError("Expected one policy line per prompt")
    return policies[0]


def _integrity(rows):
    ids, prompts = set(), set()
    owners, schedules, groups = {}, {}, {}
    pairs = defaultdict(dict)
    pair_splits = {}
    cells = defaultdict(set)
    balance = defaultdict(Counter)
    for r in rows:
        split, family, pair = r["split"], r["family"], r["pair_id"]
        field, rule, action = r["field"], r["rule"], r["action"]
        if r["id"] in ids or r["prompt"] in prompts:
            raise ValueError("Duplicate question ID or prompt")
        ids.add(r["id"])
        prompts.add(r["prompt"])
        for key in ("group", "pair_id", "family"):
            if owners.setdefault((key, r[key]), split) != split:
                raise ValueError(f"{key} overlaps between splits")
        pair_splits[pair] = split
        if groups.setdefault(r["group"], (pair, family)) != (pair, family):
            raise ValueError("Group contains multiple pairs or styles")
        if field not in ("meeting", "review", "room") or rule not in ("linked", "fixed") or (
                action not in ("keep", "move")):
            raise ValueError("Unknown schedule condition")
        lines = r["prompt"].splitlines()
        a, b = r["options"]
        question = field if field == "room" else f"{field} time"
        if (a == b or r["original"] not in (a, b) or len(lines) != 7 or
                lines[3] != f"What is the final {question}?" or
                lines[6] != "Which is correct? Answer A or B only." or
                lines[4:6] != [f"A) {a}", f"B) {b}"] or
                re.search(r"\b(gold|answer|label|pair_id)\b", " ".join(lines[:3]), re.I)):
            raise ValueError("Invalid displayed options or leaked answer marker")
        change = action == "move" and (field == "meeting" or field == "review" and rule == "linked")
        expected = "A" if (a == r["original"]) != change else "B"
        if r["gold"] != expected or r["changed"] is not change:
            raise ValueError("Gold or change label inconsistent with rule")
        facts = (r["original"], a, b, lines[0])
        if pairs[pair].setdefault(field, facts) != facts:
            raise ValueError("Answers or starting facts vary across matched styles")
        cell = field, rule, action
        if cell in cells[pair, family]:
            raise ValueError("Duplicate condition in a paired style")
        cells[pair, family].add(cell)
        balance[family, *cell][expected] += 1

    styles = defaultdict(list)
    for (pair, family), conditions in cells.items():
        if len(conditions) != 12:
            raise ValueError("Incomplete schedule group")
        styles[pair].append(family)
    layout = defaultdict(Counter)
    for pair, facts in pairs.items():
        key = facts["meeting"][0], facts["review"][0]
        if key in schedules:
            raise ValueError("Initial schedule repeated across pairs or splits")
        schedules[key] = pair
        families = tuple(sorted(styles[pair]))
        if len(families) != (6 if pair_splits[pair] == "test" else 2):
            raise ValueError("Incomplete paired schedule")
        for field, (original, a, _, _) in facts.items():
            layout[families, field]["A" if original == a else "B"] += 1
    for label, counts in (("style and condition", balance), ("style combination", layout)):
        if any(abs(c["A"] - c["B"]) > 1 for c in counts.values()):
            raise ValueError(f"Answer position imbalance by {label}")
    return dict(pairs=len(pairs), groups=len(groups), ids=len(ids),
                disjoint_splits=True, balanced_cells=len(balance), balanced_layouts=len(layout))


def _fit(train):
    """Choose a rule-length cutoff and majority actions only on training records."""
    counts = Counter((len(_policy(r)), r["rule"] == "linked") for r in train)
    cutoffs = sorted({length for length, _ in counts})
    candidates = [(t, le) for t in [cutoffs[0] - 1, *cutoffs] for le in (True, False)]

    def correct(candidate):
        t, le = candidate
        return sum(n for (length, linked), n in counts.items() if ((length <= t) == le) == linked)

    cutoff, le = max(candidates, key=correct)
    changes = defaultdict(list)
    for r in train:
        changes[r["field"], r["action"]].append(r["changed"])
    majority = {k: fmean(v) > 0.5 for k, v in changes.items()}
    return cutoff, le, majority


def _score(rows, fitted):
    cutoff, le, majority = fitted
    linked, copy, length, common, frequent, numeric, ties = [], [], [], [], [], [], []
    policies = defaultdict(dict)
    for row in rows:
        policy = _policy(row)
        policies[row["group"]][row["rule"]] = policy
        predict_link = (len(policy) <= cutoff) == le
        linked.append(predict_link == (row["rule"] == "linked"))
        field, action = row["field"], row["action"]
        change = action == "move" and (field == "meeting" or field == "review" and predict_link)
        length.append(change == row["changed"])
        common.append(majority[field, action] == row["changed"])
        copy.append(not row["changed"])
        context = "\n".join(row["prompt"].splitlines()[:3])
        a, b = row["options"]
        count_a, count_b = context.count(a), context.count(b)
        correct = ("A" if count_a >= count_b else "B") == row["gold"]
        frequent.append(correct)
        ties.append(count_a == count_b)
        if field != "room":
            numeric.append(correct)

    def mismatch(measure):
        return sum(measure(p["linked"]) != measure(p["fixed"]) for p in policies.values())

    return dict(
        n=len(rows), gold_a=sum(r["gold"] == "A" for r in rows),
        gold_b=sum(r["gold"] == "B" for r in rows),
        original_a=sum(r["original"] == r["options"][0] for r in rows),
        changed=sum(r["changed"] for r in rows),
        copy_only_accuracy=fmean(copy), majority_change_accuracy=fmean(common),
        most_mentioned_accuracy=fmean(frequent), mention_tie_rate=fmean(ties),
        most_mentioned_time_accuracy=fmean(numeric) if numeric else None,
        policy_groups=len(policies), unequal_char_counts=mismatch(len),
        unequal_word_counts=mismatch(lambda s: len(s.split())),
        rule_length_accuracy=fmean(linked), length_based_edit_accuracy=fmean(length),
    )


def audit(development, evaluation, prior=None):
    """Check fresh data before model fitting. Return aggregates, never prompts."""
    parts = {"train": [], "validation": [], "test": []}
    for r in development:
        if r["split"] not in ("train", "validation"):
            raise ValueError("Development contains a non-development split")
        parts[r["split"]].append(r)
    for r in evaluation:
        if r["split"] != "test":
            raise ValueError("Evaluation contains a non-test split")
        parts["test"].append(r)
    if not all(parts.values()):
        raise ValueError("Expected train, validation and test examples")
    checks = _integrity(r for rows in parts.values() for r in rows)
    fitted = _fit(parts["train"])
    result = {
        "integrity": checks,
        "shortcuts": {
            "fit_split": "train",
            "rule_length": f"linked if characters {'<=' if fitted[1] else '>'} {fitted[0]}",
            "majority_change": "Most common change by field and requested action. Ties preserve.",
            "length_based_edit": "Given field and action, infer dependency from policy length.",
            "most_mentioned": "Count exact choices in facts, policy and request. Ties choose A.",
        },
        "splits": {},
    }
    for split, rows in parts.items():
        fields = defaultdict(list)
        families = defaultdict(list)
        for r in rows:
            fields[r["field"]].append(r)
            families[r["family"]].append(r)
        result["splits"][split] = {
            **_score(rows, fitted),
            "fields": {k: _score(v, fitted) for k, v in sorted(fields.items())},
            "families": {k: _score(v, fitted) for k, v in sorted(families.items())},
        }
    if prior is not None:
        result["prior_post_hoc"] = prior_post_hoc(prior)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=_ROOT / "data/development.jsonl")
    parser.add_argument("--evaluation", type=Path, default=_ROOT / "data/evaluation.jsonl")
    parser.add_argument("--prior", type=Path, default=Path("artifacts/paired/input.jsonl"))
    parser.add_argument("--output", type=Path, default=_ROOT / "report/shortcut.json")
    args = parser.parse_args(argv)
    try:
        prior = _read(args.prior) if args.prior.is_file() else None
        result = audit(_read(args.development), _read(args.evaluation), prior)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(args.output)


if __name__ == "__main__":
    main()
