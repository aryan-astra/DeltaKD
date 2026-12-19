"""Matched calendar questions with rule-derived labels, independent of any model."""

from itertools import product
from random import Random

_FIELDS = ("meeting", "review", "room")
_ROOMS = ("Cedar", "Maple", "Birch", "Willow", "Oak", "Pine", "Elm", "Ash")
# Each wording family has linked/fixed rules and keep/move requests.
_FAMILIES = {
    "train": (
        ("Review was at {review}. Always keep it {gap} minutes before the meeting.",
         "The original gap was {gap} minutes. Always keep the review at {review}.",
         "Keep the meeting at {start}.", "Move the meeting to {end}."),
        ("Keep the {gap} minutes between events even if the review leaves {review}.",
         "Keep the review at {review} even if the gap changes from {gap} minutes.",
         "Leave the meeting at {start}.", "Reschedule the meeting for {end}."),
    ),
    "validation": (
        ("The review's {review} start can change. The {gap} minutes of separation cannot.",
         "The {gap} minutes of separation can change. The review's {review} start cannot.",
         "Retain the {start} meeting time.", "Use {end} as the new meeting time."),
        ("Preserve the {gap} minutes between starts rather than the {review} review time.",
         "Preserve the {review} review time rather than the {gap} minutes between starts.",
         "Stick with {start} for the meeting.", "Switch the meeting to {end}."),
    ),
    "test": (
        ("Binding rule: {gap} minutes before the meeting. Previous review time: {review}.",
         "Binding rule: review at {review}. Previous gap: {gap} minutes before the meeting.",
         "The meeting should still begin at {start}.",
         "The meeting should now begin at {end}."),
        ("If the meeting moves, shift the {review} review to stay {gap} minutes earlier.",
         "If the meeting moves, ignore the old {gap} minutes gap and retain the {review} review.",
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
                question = (f"What is the final {what}?\nA) {options[0]}\nB) {options[1]}\n"
                            "Which is correct? Answer A or B only.")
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
