"""Exploratory wording check on fresh schedules, independent of the frozen evaluation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .schedules import _FAMILIES, generate as schedules

_DEFAULT = Path("artifacts/paired/input.jsonl")


def _times(group):
    # Meeting and review start the first and second field quartets, respectively.
    return group[0]["original"], group[4]["original"]


def _render(group, pair_id, variant):
    start, review = _times(group)
    end, = (v for v in group[0]["options"] if v != start)
    linked, fixed, keep, move = (
        text.format(start=start, review=review, end=end, gap=group[0]["offset_minutes"])
        for text in _FAMILIES["test"][variant]
    )
    name = f"{pair_id}-{variant}"
    for row in group:
        facts, _, _, question = row["prompt"].split("\n", 3)
        policy = linked if row["rule"] == "linked" else fixed
        request = keep if row["action"] == "keep" else move
        yield {
            **row, "pair_id": pair_id, "group": name, "family": f"test-{variant}",
            "id": f"{name}-{row['field']}-{row['rule']}-{row['action']}",
            "prompt": f"{facts}\n{policy}\n{request}\n{question}",
            "options": row["options"].copy(),
        }


def generate(seed=2027) -> list[dict]:
    """Keep ten fresh schedules per A/B ordering of the three original values."""
    original = schedules()
    excluded = {_times(original[i:i + 12]) for i in range(0, len(original), 12)}
    if len(excluded) != 300:
        raise ValueError("Expected 300 distinct original schedules")
    candidates = schedules(seed=seed, n_train=0, n_val=0, n_test=380)
    counts = Counter()
    rows = []
    for i in range(0, len(candidates), 12):
        group = candidates[i:i + 12]
        key = _times(group)
        positions = tuple(r["options"].index(r["original"]) for r in group[::4])
        if key in excluded or counts[positions] == 10:
            continue
        pair_id = f"paired-{sum(counts.values()):04d}"
        for variant in (0, 1):
            rows.extend(_render(group, pair_id, variant))
        excluded.add(key)
        counts[positions] += 1
        if len(rows) == 1920:
            return rows
    raise ValueError("Not enough eligible schedules to balance all eight A/B orderings")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_DEFAULT)
    path = parser.parse_args(argv).output
    rows = generate()
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    print(path, len(rows), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
