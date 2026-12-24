"""A post-pilot challenge. Separate calendar execution from interpreting a rule."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import paired_prompts, robust_data, schedules
from .robust_audit import INPUTS
from .robust_inputs import swap

# X is the invariant, Y the quantity allowed to vary. Each of the 12 blocks
# tests a pair of constructions with opposite order of mention. We exchange
# the two noun phrases within each construction, leaving the word counts intact.
BLOCKS = (
    ("the delay between starts", "the scheduled review time",
     "Honor {x}. Feel free to alter {y}.",
     "There is flexibility on {y}, but none on {x}."),
    ("the length of the gap", "the review's start time",
     "I can compromise on {y}. I cannot compromise on {x}.",
     "Do not disturb {x}. If necessary, revise {y}."),
    ("the interval between the two events", "the hour and minute of the review",
     "My only hard requirement concerns {x}, not {y}.",
     "In a conflict between {y} and {x}, the latter wins."),
    ("the lead before the meeting", "the start shown for the review",
     "Discard the constraint on {y} and enforce the one on {x}.",
     "Respect {x}, even at the expense of {y}."),
    ("the spacing of the two appointments", "the review's clock reading",
     "I need {x} unchanged. You have discretion over {y}.",
     "There are two settings, {y} and {x}. Only the second is locked."),
    ("the advance interval", "the original review slot",
     "A change to {y} is fine. A change to {x} would break our agreement.",
     "The unalterable part is {x}. The negotiable part is {y}."),
    ("the time between the two starts", "the time printed beside the review",
     "Retain {x}. Do not worry about retaining {y}.",
     "Leave {y} unconstrained while holding {x} constant."),
    ("the review's lead in minutes", "the review's starting hour and minute",
     "It is {y} that may vary, whereas {x} may not.",
     "Treat {x} as a requirement and {y} as a preference. Meet the requirement."),
    ("the separation in minutes", "the clock time of the review",
     "Two priorities are {x} and {y}. The former must remain as booked.",
     "Changing {y} is preferable to changing {x}."),
    ("the amount of time before the meeting", "the scheduled beginning of the review",
     "Preserving {y} would be nice, yet only {x} is mandatory.",
     "Only {x} is protected. You may reset {y}."),
    ("the start-to-start gap", "the start of the review on the clock",
     "Put a lock on {x}. Release the lock on {y}.",
     "What may change? {y}. What must not change? {x}."),
    ("the difference between start times", "the initial review time",
     "I no longer insist on {y}. I still insist on {x}.",
     "Do whatever it takes to preserve {x}, including changing {y}."),
)


def _unseen():
    # Fact order differs across prompts. Exclude by role, not time of appearance.
    def identity(row):
        facts = row["prompt"].splitlines()[0]
        return tuple(re.search(label + r" at (\d\d:\d\d)", facts)[1]
                     for label in ("Meeting", "Review"))

    used = {identity(row) for rows in (schedules.generate(), paired_prompts.generate(),
                                        robust_data.generate()) for row in rows}
    if len(used) != 556:
        raise ValueError("Unknown prior schedule universe")
    pool = schedules.generate(seed=4063, n_train=0, n_val=0, n_test=960)
    buckets = defaultdict(list)
    for i in range(0, len(pool), 12):
        group = pool[i:i+12]
        if identity(group[0]) in used:
            continue
        start, review = identity(group[0])
        end, = set(group[0]["options"]) - {start}
        if end == review or start in group[4]["options"]:
            continue
        buckets[group[4]["gold"], end > start].append(group)
    return buckets


def challenge():
    pool = _unseen()
    rows = []
    for block, (gap, clock, left, right) in enumerate(BLOCKS):
        for side, frame in enumerate((left, right)):
            style = 2 * block + side
            for j in range(4):
                group = pool["AB"[j % 2], j // 2 == 1].pop()
                start, review = group[0]["original"], group[4]["original"]
                end, = set(group[0]["options"]) - {start}
                prefix = (f"The review starts at {review}, {group[0]['offset_minutes']} minutes "
                          "before the meeting. ")
                linked, fixed = (prefix + frame.format(x=x, y=y)
                                 for x, y in ((gap, clock), (clock, gap)))
                if Counter(re.findall(r"\w+", linked.lower())) != Counter(re.findall(r"\w+", fixed.lower())):
                    raise ValueError("Unmatched policies")
                pair = f"novel-{style:02}-{j}"
                for r in group:
                    facts, _, _, question = r["prompt"].split("\n", 3)
                    rule = linked if r["rule"] == "linked" else fixed
                    request = (f"The meeting remains at {start}." if r["action"] == "keep"
                               else f"Set the meeting to {end} instead.")
                    middle = (request, rule) if (j % 2) ^ (j // 2) else (rule, request)
                    row = dict(r, pair_id=pair, family=f"novel-{style:02}", group=pair,
                               prompt="\n".join([facts, *middle, question]), reversed=False,
                               id=f"{pair}-{r['field']}-{r['rule']}-{r['action']}")
                    rows.append(row)
                    if row["field"] == "review":
                        rows.append(dict(swap(row), id=row["id"]+"-reversed", reversed=True))
    return rows


def policy(text):
    """Only use the incoming text. This task has a documented four-line grammar."""
    facts, first, second, question, *tail = text.splitlines()
    rules = [line for line in (first, second) if "minutes" in line]
    if len(rules) != 1:
        raise ValueError("Cannot isolate the policy")
    return rules[0]


def encode_cases(rows, train=False):
    """One pair of texts for each schedule/wording. No test labels in feature extraction."""
    pairs = defaultdict(dict)
    for row in rows:
        if row["field"] != "review":
            continue
        key = row["group"], row["family"]
        text = policy(row["prompt"])
        if pairs[key].setdefault(row["rule"], text) != text:
            raise ValueError("Policy changed with answer or request")
    out = []
    for (group, family), texts in sorted(pairs.items()):
        if len(set(texts.values())) != 2:
            raise ValueError("Expected two distinct policies")
        for rule in ("linked", "fixed"):
            text = texts[rule]
            item = dict(key=hashlib.sha256((group + "\n" + text).encode()).hexdigest(), text=text)
            if train:
                item.update(family=family, group=group, linked=rule == "linked")
            out.append(item)
    if not train:
        out.sort(key=lambda r: r["key"])
    return out


def save(path, rows):
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Refuse to overwrite {path}")
    if not path.exists():
        path.write_bytes(data)
    print(path.name, len(rows), hashlib.sha256(data).hexdigest())


def main():
    base = Path("artifacts")
    dest = base / "policy/data"
    dest.mkdir(parents=True, exist_ok=True)
    def read(which):
        data = (base / f"robust/data/{which}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != INPUTS[which]:
            raise ValueError(which)
        return [r for r in map(json.loads, data.splitlines()) if r["field"] == "review"]
    development = read("development")
    holdout = read("heldout")
    fresh = challenge()
    save(dest / "train.jsonl", encode_cases([r for r in development if r["split"] == "train"], True))
    validation = encode_cases([r for r in development if r["split"] == "validation"])
    previous, novel = encode_cases(holdout), encode_cases(fresh)
    save(dest / "validation.jsonl", validation)
    save(dest / "previous.jsonl", previous)
    save(dest / "challenge.jsonl", fresh)
    save(dest / "novel.jsonl", novel)
    save(dest / "queries.jsonl", sorted(validation + previous + novel, key=lambda r: r["key"]))


if __name__ == "__main__":
    main()
