"""Adapted MultiWOZ 2.4 A/B transfer diagnostic, separate from official JGA.

Only validation informs distractor vocabulary. A change replaces one occupied
slot, while a no-op leaves the entire tracked state unchanged. A capped sample
alternates the two classes, with ordering within each decided by a stable hash.
"""

import argparse
import hashlib
import io
import json
import re
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

REVISION = "6807c1d85f547fcaae10494d26991d2d37c90a63"
URL = f"https://raw.githubusercontent.com/smartyfh/MultiWOZ2.4/{REVISION}/data/MULTIWOZ2.4.zip"
SHA256 = "d4c66523614af016c1d2dafa35b4a548c96cb9ffadb71338937b60ac51272fe5"
SIZE = 13_790_771
CACHE = Path("artifacts/data/MULTIWOZ2.4.zip")
SPLITS = {"validation": "valListFile.json", "test": "testListFile.json"}

# No names, locations more specific than an area, contact or reservation IDs.
FIELDS = {
    "hotel": {"area", "day", "people", "pricerange", "stars", "stay", "type"},
    "restaurant": {"area", "day", "food", "people", "pricerange", "time"},
    "attraction": {"area", "type"},
    "train": {"arriveBy", "day", "leaveAt", "people"},
}
SENSITIVE = re.compile(
    r"@|\b(?:address|postcode|post code|phone|reference|ref|taxi|police|hospital|"
    r"street|road|lane|avenue|drive|rd|st|cb\d\w*)\b|\d{5}|\b(?=\w*\d)\w{7,}\b",
    re.I,
)


def archive_bytes(path=CACHE):
    """Verify both fresh and cached data before opening the ZIP in memory."""
    cached = path.exists()
    with (path.open("rb") if cached else urllib.request.urlopen(URL, timeout=60)) as stream:
        data = stream.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"MultiWOZ archive integrity check failed. Check {path} before retrying.")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(path)
    return data


def state(turn):
    return {
        f"{domain}.{key}": value.strip().lower()
        for domain, record in turn["metadata"].items()
        for section in ("book", "semi")
        for key, value in record.get(section, {}).items()
        if isinstance(value, str) and value.strip().lower() not in ("", "none", "not mentioned")
    }


def eligible(field, value):
    domain, key = field.split(".")
    return (key in FIELDS.get(domain, ()) and value != "dontcare"
            and bool(re.fullmatch(r"[a-z ]{2,35}|\d{1,2}(?::\d{2})?", value)))


def vocabulary(dialogues, validation_ids):
    values = defaultdict(set)
    for name in validation_ids:
        for turn in dialogues[name]["log"][1::2]:
            for field, value in state(turn).items():
                if eligible(field, value):
                    values[field].add(value)
    return {field: sorted(options) for field, options in values.items()}


def rank(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def examples(group, turns, split, vocab):
    for i in range(2, len(turns) - 1, 2):
        # Metadata on the *following* assistant turn labels the user's request.
        # Never show that assistant utterance, its metadata, or the dialogue goal.
        prior, current = state(turns[i - 1]), state(turns[i + 1])
        diff = [k for k in prior.keys() | current.keys() if prior.get(k) != current.get(k)]
        if len(diff) > 1:
            continue
        candidates = sorted(k for k in (diff or prior)
                            if k in prior and k in current and eligible(k, prior[k])
                            and eligible(k, current[k]) and any(v != prior[k] for v in vocab.get(k, ())))
        history = [" ".join(t["text"].split()) for t in turns[i - 2:i + 1]]
        if not candidates or any(SENSITIVE.search(t) or len(t) > 260 for t in history):
            continue
        key = f"mw24/{group}/{i // 2 + 1}"
        field = candidates[rank(key) % len(candidates)]
        uid = f"{key}/{field}"
        old = prior[field]
        foils = [v for v in vocab[field] if v != old]
        alternative = current[field] if diff else foils[rank("foil/" + uid) % len(foils)]
        options = [old, alternative]
        if rank("order/" + uid) % 2:
            options.reverse()
        prompt = (
            f"User: {history[0]}\nAssistant: {history[1]}\n"
            f"Previous value of {field}: {old}\nUser: {history[2]}\n"
            f"What is the current value of {field}?\nA) {options[0]}\nB) {options[1]}\n"
            "Which is correct? Answer A or B only."
        )
        yield {"id": uid, "group": group, "split": split, "field": field,
               "benchmark": "multiwoz", "prompt": prompt,
               "gold": "AB"[options.index(current[field])], "changed": bool(diff)}


def build(split, limit=0):
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    with zipfile.ZipFile(io.BytesIO(archive_bytes())) as z:
        with z.open("MULTIWOZ2.4/data.json") as stream:
            dialogues = json.load(stream)
        ids = {s: z.read("MULTIWOZ2.4/" + name).decode().splitlines()
               for s, name in SPLITS.items()}
    if set(ids["validation"]) & set(ids["test"]):
        raise ValueError("Overlapping MultiWOZ dialogue splits")
    vocab = vocabulary(dialogues, ids["validation"])
    buckets = ([], [])
    for group in ids[split]:
        for row in examples(group, dialogues[group]["log"], split, vocab):
            buckets[row["changed"]].append(row)
    for bucket in buckets:
        bucket.sort(key=lambda row: rank("sample/" + row["id"]))
    rows = [row for pair in zip_longest(*buckets) for row in pair if row]
    return rows[:limit or None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 keeps all eligible rows")
    args = parser.parse_args()
    if args.output.resolve() == CACHE.resolve():
        parser.error("Output path must differ from the archive cache")
    rows = build(args.split, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    payload = data.encode("utf-8")
    args.output.write_bytes(payload)
    print(f"{args.split}: {len(rows)} rows, {sum(r['changed'] for r in rows)} changes, "
          f"sha256={hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
