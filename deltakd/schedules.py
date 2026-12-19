"""Matched calendar questions with rule-derived labels, independent of any model."""

from itertools import product
from random import Random

_FIELDS = ("meeting", "review", "room")
_ROOMS = ("Cedar", "Maple", "Birch", "Willow", "Oak", "Pine", "Elm", "Ash")
# Each wording family has linked/fixed rules and keep/move requests.
_FAMILIES = {
    "train": (
        ("The review is always {gap} minutes before the meeting.",
         "The review stays at {review} regardless of the meeting.",
         "Keep the meeting at {start}.", "Move the meeting to {end}."),
        ("Schedule the review {gap} minutes ahead of the meeting.",
         "Lock the review at {review} even if the meeting shifts.",
         "Leave the meeting at {start}.", "Reschedule the meeting for {end}."),
    ),
    "validation": (
        ("The review must precede the meeting by {gap} minutes.",
         "The review has an independent start time of {review}.",
         "Retain the {start} meeting time.", "Use {end} as the new meeting time."),
        ("Maintain a {gap}-minute gap from review start to meeting start.",
         "The review begins at {review} under all circumstances.",
         "Stick with {start} for the meeting.", "Switch the meeting to {end}."),
    ),
    "test": (
        ("Count back {gap} minutes from the meeting to set the review time.",
         "No meeting change can alter the {review} review time.",
         "The meeting should still begin at {start}.",
         "The meeting should now begin at {end}."),
        ("Whenever the meeting starts, the review starts {gap} minutes earlier.",
         "Whenever the meeting starts, the review starts at {review}.",
         "Confirm the original {start} meeting.", "Shift the meeting start to {end}."),
    ),
}


def _clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _balanced(count, rng):
    flags = [0, 1] * (count // 2)
    if count % 2:
        flags.append(rng.randrange(2))
    rng.shuffle(flags)
    return flags


def generate(seed=42, n_train=180, n_val=40, n_test=80) -> list[dict]:
    """Return 12 rows per group. No two groups share the same initial time pair."""
    counts = (n_train, n_val, n_test)
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Split sizes must be nonnegative integer group counts")
    rng = Random(seed)
    # Assign initial schedules without replacement before any prompt expansion.
    pool = list(product(range(8 * 60, 18 * 60, 5), range(15, 121, 15)))
    if sum(counts) > len(pool):
        raise ValueError(f"At most {len(pool)} distinct initial schedules are available")
    rng.shuffle(pool)
    rows = []
    for split, n in zip(_FAMILIES, counts):
        families = _balanced(n, rng)
        order = {field: _balanced(n, rng) for field in _FIELDS}
        for i in range(n):
            start, gap = pool.pop()
            end = rng.choice([start + shift for shift in range(-120, 121, 15)
                              if shift and 480 <= start + shift <= 1080])
            room, other = rng.sample(_ROOMS, 2)
            original = dict(meeting=_clock(start), review=_clock(start - gap), room=room)
            alternative = dict(meeting=_clock(end), review=_clock(end - gap), room=other)
            facts = [f"Meeting at {original['meeting']}", f"Review at {original['review']}",
                     f"Room {room}"]
            rng.shuffle(facts)
            prior = ". ".join(facts) + "."
            family = families[i]
            linked, fixed, keep, move = (
                template.format(gap=gap, review=original["review"],
                                start=original["meeting"], end=alternative["meeting"])
                for template in _FAMILIES[split][family]
            )
            group = f"schedule-{split}-{i:04d}"
            for field in _FIELDS:
                options = [original[field], alternative[field]]
                if order[field][i]:
                    options.reverse()
                what = "room" if field == "room" else f"{field} time"
                question = f"Final {what}? A) {options[0]} B) {options[1]}. Answer A or B."
                for rule, policy in (("linked", linked), ("fixed", fixed)):
                    for action, request in (("keep", keep), ("move", move)):
                        changed = action == "move" and (
                            field == "meeting" or (field == "review" and rule == "linked")
                        )
                        value = alternative[field] if changed else original[field]
                        rows.append({
                            "id": f"{group}-{field}-{rule}-{action}",
                            "group": group, "field": field, "split": split,
                            "benchmark": "schedule", "rule": rule, "action": action,
                            "prompt": f"{prior}\n{policy}\n{request}\n{question}",
                            "gold": "AB"[options.index(value)], "changed": changed,
                            "options": options.copy(), "original": original[field],
                            "family": f"{split}-{family}", "offset_minutes": gap,
                        })
    return rows
