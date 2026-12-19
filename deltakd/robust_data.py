"""Build the fresh, paired-style calendar study without touching earlier data."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random

from . import paired_prompts, schedules

# Entries contain two policies and two requests. The order of presentation
# varies by family, independently of policy and action.
_TRAIN = tuple(f for split in schedules._FAMILIES.values() for f in split) + (
    ("The review was set for {review}, {gap} minutes before the meeting. "
     "Keep the lead time and adjust the review time as needed.",
     "The review was set for {review}, {gap} minutes before the meeting. "
     "Keep the review time and adjust the lead time as needed.",
     "Please leave the meeting scheduled for {start}.", "Please put the meeting at {end}."),
    ("Calendar note: preserve the gap of {gap} minutes before the meeting. "
     "Allow the review start of {review} to change.",
     "Calendar note: preserve the review start of {review}. "
     "Allow the gap of {gap} minutes before the meeting to change.",
     "Meeting request: stay at {start}.", "Meeting request: change to {end}."),
)
_VALIDATION = (
    ("The review currently starts at {review}. It must always lead the meeting by {gap} minutes.",
     "The review currently leads the meeting by {gap} minutes. It must always start at {review}.",
     "The organizer has confirmed the {start} meeting.",
     "The organizer has changed the meeting time to {end}."),
    ("The review was scheduled for {review}, {gap} minutes before the meeting. "
     "Give the interval priority over the review start time.",
     "The review was scheduled for {review}, {gap} minutes before the meeting. "
     "Give the review start time priority over the interval.",
     "Make no change to the {start} meeting.", "Change the meeting from {start} to {end}."),
)
_TEST = (
    ("I booked my review for {review}, {gap} minutes before our original meeting time. Please keep that exact gap.",
     "I booked my review for {review}, {gap} minutes before our original meeting time. Keep that exact start time.",
     "Let's meet at {start} as planned.", "Let's meet at {end} instead."),
    ("Review settings: clock time {review}, lead time {gap} minutes before the meeting. "
     "Recalculate the clock time. Preserve the lead time.",
     "Review settings: clock time {review}, lead time {gap} minutes before the meeting. "
     "Recalculate the lead time. Preserve the clock time.",
     "Meeting update: original start of {start} confirmed.",
     "Meeting update: replace the original start with {end}."),
    ("The review was booked for {review} to give us {gap} minutes before the meeting. "
     "That lead time must stay the same.",
     "The review was booked for {review} to give us {gap} minutes before the meeting. "
     "Its clock time must stay the same.",
     "We agreed to go ahead with the meeting at {start}.",
     "We agreed to move the meeting from {start} to {end}."),
    ("The review was set for {review}, {gap} minutes before the meeting. "
     "Shift the review by the same amount as the meeting.",
     "The review was set for {review}, {gap} minutes before the meeting. "
     "Leave the review at its original time on the clock.",
     "Keep our current {start} slot for the meeting.",
     "Book the {end} slot for the meeting instead."),
    ("For the review, what matters is the lead of {gap} minutes before the meeting. "
     "The listed start of {review} is incidental.",
     "For the review, what matters is the listed start of {review}. "
     "The lead of {gap} minutes before the meeting is incidental.",
     "The meeting is going ahead at its original time of {start}.",
     "The meeting has been rescheduled to {end}."),
    ("Scheduling agreement: the review must start {gap} minutes before the meeting. "
     "Its original start at {review} is flexible.",
     "Scheduling agreement: the review must start at {review}. "
     "Its original start {gap} minutes before the meeting is flexible.",
     "No revision to the meeting start of {start} is needed.",
     "Revise the meeting start to {end}."),
)
_STYLES = {"train": _TRAIN, "validation": _VALIDATION, "test": _TEST}
_REQUEST_FIRST = {"train": {6, 7}, "validation": {1}, "test": {0, 3, 5}}


def _fresh_groups(seed):
    """Exclude earlier time pairs before sampling and stratify by answer positions."""
    used = set()
    for rows in (schedules.generate(), paired_prompts.generate()):
        used.update((rows[i]["original"], rows[i + 4]["original"])
                    for i in range(0, len(rows), 12))
    if len(used) != 380:
        raise ValueError("Expected 380 earlier schedules")
    pool = schedules.generate(seed=seed, n_train=0, n_val=0, n_test=960)
    buckets = defaultdict(list)
    for i in range(0, len(pool), 12):
        group = pool[i:i + 12]
        times = group[0]["original"], group[4]["original"]
        if times not in used:
            used.add(times)
            order = tuple(row["gold"] for row in group[::4])  # linked/keep
            buckets[order].append(group)
    if len(buckets) != 8 or min(map(len, buckets.values())) < 22:
        raise ValueError("Insufficient fresh schedules for balanced splits")
    return buckets


def _training_pairs():
    # Four disjoint rounds of a round robin. Skip the same round for each
    # layout and its A/B complement. Each style pair sees three A and three
    # B originals per field. Each style sees all eight layouts three times.
    ring = list(range(8))
    rounds = []
    for _ in range(4):
        rounds.append(list(zip(ring[:4], reversed(ring[4:]))))
        ring = [ring[0], ring[-1], *ring[1:-1]]
    for layout in range(8):
        for idx, pairs in enumerate(rounds):
            if idx != min(layout, 7 - layout):
                yield from pairs


def _render(group, split, pair_id, style):
    family = f"{split}-{style}"
    name = f"{pair_id}-{family}"
    start = group[0]["original"]
    end, = (v for v in group[0]["options"] if v != start)
    linked, fixed, keep, move = (
        text.format(start=start, end=end, review=group[4]["original"], gap=group[0]["offset_minutes"])
        for text in _STYLES[split][style]
    )
    rows = []
    for row in group:
        facts, _, _, question = row["prompt"].split("\n", 3)
        policy = linked if row["rule"] == "linked" else fixed
        request = keep if row["action"] == "keep" else move
        middle = (request, policy) if style in _REQUEST_FIRST[split] else (policy, request)
        rows.append({
            **row, "split": split, "pair_id": pair_id, "group": name, "family": family,
            "domain": "calendar", "id": f"{name}-{row['field']}-{row['rule']}-{row['action']}",
            "prompt": "\n".join((facts, *middle, question)), "options": row["options"].copy(),
        })
    return rows


def generate(seed=2028) -> list[dict]:
    buckets = _fresh_groups(seed)
    rng = Random(seed)
    train_pairs = _training_pairs()
    rows = []
    for split, per_order in (("train", 12), ("validation", 2), ("test", 8)):
        cases = []
        for order in product("AB", repeat=3):
            for _ in range(per_order):
                styles = next(train_pairs) if split == "train" else range(len(_STYLES[split]))
                cases.append((buckets[order].pop(), styles))
        rng.shuffle(cases)
        for index, (group, styles) in enumerate(cases):
            pair_id = f"robust-{split}-{index:04d}"
            variants = [_render(group, split, pair_id, style) for style in styles]
            if split == "train":
                for field in (0, 4, 8):
                    for variant in variants:
                        rows.extend(variant[field:field + 4])
            else:
                for variant in variants:
                    rows.extend(variant)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/robust/data"))
    folder = parser.parse_args(argv).folder
    paths = folder / "development.jsonl", folder / "evaluation.jsonl"
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    rows = generate()
    folder.mkdir(parents=True, exist_ok=True)
    for path, test in zip(paths, (False, True)):
        records = [r for r in rows if (r["split"] == "test") == test]
        data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode("utf8")
        with path.open("xb") as stream:
            stream.write(data)
        print(path, len(records), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
