"""Prepare immutable, separate training and evaluation inputs for the order check."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

_CELLS = tuple(product(("linked", "fixed"), ("keep", "move")))
_FIELDS = ("meeting", "review", "room")


def _choice_lines(options):
    return f"\nA) {options[0]}\nB) {options[1]}\nWhich is correct? Answer A or B only."


def _verify_choice(row):
    """Check the visible answer against the rule, including unchanged values."""
    options, gold = row["options"], row["gold"]
    if (len(options) != 2 or len(set(options)) != 2 or row["original"] not in options
            or gold not in ("A", "B") or not row["prompt"].endswith(_choice_lines(options))):
        raise ValueError(f"Invalid options or prompt for {row['id']}")
    moved = row["action"] == "move" and (
        row["field"] == "meeting" or (row["field"] == "review" and row["rule"] == "linked")
    )
    if row["changed"] is not moved or (options["AB".index(gold)] != row["original"]) != moved:
        raise ValueError(f"Incorrect answer for {row['id']}")


def swap(row):
    _verify_choice(row)
    options = row["options"][::-1]
    stem = row["prompt"].removesuffix(_choice_lines(row["options"]))
    result = {**row, "options": options, "gold": "B" if row["gold"] == "A" else "A",
              "prompt": stem + _choice_lines(options)}
    _verify_choice(result)
    return result


def _verify_schedule(rows, split, pairs, styles):
    """Check field-major train pairs and style-major validation/test blocks."""
    block = 12 * styles
    if len(rows) != pairs * block:
        raise ValueError(f"Wrong number of {split} schedule rows")
    for i in range(pairs):
        case = rows[i * block:(i + 1) * block]
        pair = f"robust-{split}-{i:04d}"
        families = ([case[0]["family"], case[4]["family"]] if split == "train"
                    else [f"{split}-{j}" for j in range(styles)])
        if len(set(families)) != styles:
            raise ValueError(f"Duplicate family in {pair}")
        for fi, field in enumerate(_FIELDS):
            for si, family in enumerate(families):
                pos = 4 * (fi * styles + si if split == "train" else si * 3 + fi)
                group = f"{pair}-{family}"
                reference = case[4 * (fi * styles if split == "train" else fi)]
                for row, (rule, action) in zip(case[pos:pos + 4], _CELLS):
                    expected = dict(benchmark="schedule", split=split, field=field,
                                    pair_id=pair, family=family, group=group, rule=rule,
                                    action=action, id=f"{group}-{field}-{rule}-{action}")
                    if (any(row.get(k) != v for k, v in expected.items())
                            or any(row[k] != reference[k] for k in ("options", "original", "offset_minutes"))
                            or row["prompt"].split("\n", 1)[0] != case[0]["prompt"].split("\n", 1)[0]):
                        raise ValueError(f"Mismatched schedule metadata in {pair}")
                    _verify_choice(row)


def mirror(development):
    train = [r for r in development if r["split"] == "train"]
    validation = [r for r in development if r["split"] == "validation"]
    if development != train + validation:
        raise ValueError("Expected only training followed by validation")
    _verify_schedule(train, "train", 96, 2)
    _verify_schedule(validation, "validation", 16, 2)
    return [swap(r) if i % 8 >= 4 else r for i, r in enumerate(train)] + validation


def heldout(evaluation, copa):
    _verify_schedule(evaluation, "test", 64, 6)
    if len(copa) != 100 or any(
        row["benchmark"] != "copa" or row["split"] != "validation" or row["field"] != "choice"
        or row["gold"] not in ("A", "B") or not row["prompt"]
        for row in copa
    ):
        raise ValueError("Expected all 100 labeled COPA validation questions")
    rows = [{**row, "reversed": False} for row in evaluation]
    rows.extend({**swap(row), "id": row["id"] + "-reversed", "reversed": True}
                for row in evaluation if row["field"] == "review")
    return rows + copa


def _read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/robust/data"))
    parser.add_argument("--copa", type=Path, default=Path("artifacts/data/copa.jsonl"))
    parser.add_argument("--stage", choices=("development", "evaluation", "both"), default="both")
    args = parser.parse_args(argv)
    folder = args.folder
    outputs = {}
    dev = _read(folder / "development.jsonl")
    if args.stage != "evaluation":
        outputs[folder / "mirrored.jsonl"] = mirror(dev)
    if args.stage != "development":
        test = heldout(_read(folder / "evaluation.jsonl"), _read(args.copa))
        ids = [r["id"] for r in dev + test]
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated ID within or across study inputs")
        outputs[folder / "heldout.jsonl"] = test
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    for path, records in outputs.items():
        data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode("utf-8")
        with path.open("xb") as stream:
            stream.write(data)
        print(path, len(records), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
