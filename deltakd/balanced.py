"""Prepare an evaluation-only slice of the authors' Balanced COPA train.csv.

Balanced COPA (Kavumba et al.), https://huggingface.co/datasets/pkavumba/balanced-copa
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Adaptation: exclude earlier COPA items and a contradictory pair, trim whitespace,
match answer positions by text and render the project's A/B questions.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

from . import copa

CARD = "https://huggingface.co/datasets/pkavumba/balanced-copa"
REVISION = "813bd03cd6e07d9bd8d7333896ad5d40abb95ea9"
URL = f"{CARD}/resolve/{REVISION}/train.csv"
SIZE = 111_753
SHA256 = "650ec76d0b0b46511bcf68702f9e371cc3d9ad3074f947659d98155cc19d56ef"
OUTPUT = Path("artifacts/transfer/data/balanced.jsonl")
EARLIER = Path("artifacts/data/copa.jsonl")
EARLIER_SHA256 = "7dfcea59e8610dc770a7d86d792f0429577424362f616d7e9d1c9ba4b29dff87"


def source_bytes(path):
    cached = path.exists()
    with (path.open("rb") if cached else urlopen(URL, timeout=45)) as stream:
        data = stream.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Balanced COPA source SHA-256 mismatch")
    if not cached:
        with path.open("xb") as stream:
            stream.write(data)
    return data


def earlier_prompts():
    if EARLIER.is_file():
        data = EARLIER.read_bytes()
    else:
        # Recreate the same reference in memory on a clean checkout.
        with urlopen(copa.URL, timeout=45) as stream:
            rows = copa.validation_records(stream.read(copa.SIZE + 1))
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    if hashlib.sha256(data).hexdigest() != EARLIER_SHA256:
        raise ValueError("Expected the pinned 100 earlier COPA examples")
    return [json.loads(line)["prompt"] for line in data.splitlines()]


def choices(row):
    return [row["choice1"].strip(), row["choice2"].strip()]


def matched_pair(original, companion):
    """Place both gold answers in the original option order, even if labels coincide."""
    index = int(original["id"])
    group = f"balanced-{index:03d}"
    options = choices(original)
    if (int(companion["id"]) != index + 1000 or original["mirrored"] != "False"
            or companion["mirrored"] != "True" or original["question"] != companion["question"]
            or original["premise"].strip() == companion["premise"].strip()
            or not all(options) or len(set(options)) != 2
            or set(choices(companion)) != set(options)):
        raise ValueError(f"Invalid contrast in {group}")
    result = []
    for role, row in (("original", original), ("companion", companion)):
        if row["label"] not in ("0", "1"):
            raise ValueError(f"Invalid label in {group}")
        answer = choices(row)[int(row["label"])]
        item = copa.format_item({
            "idx": index, "question": row["question"], "premise": row["premise"].strip(),
            "choice1": options[0], "choice2": options[1], "label": options.index(answer),
        })
        result.append({
            **item, "id": f"{group}-{role}", "group": group, "split": "test",
            "benchmark": "balanced", "role": role, "source_id": int(row["id"]),
            "question": row["question"], "options": options,
        })
    if result[0]["gold"] == result[1]["gold"]:
        raise ValueError(f"Expected opposite answers in {group}")
    return result


def records(data, previous):
    source = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    by_id = {int(row["id"]): row for row in source}
    if len(source) != 1000 or set(by_id) != set(range(1, 501)) | set(range(1001, 1501)):
        raise ValueError("Incomplete or duplicate Balanced COPA IDs")
    # Compare premises and unordered pairs separately, regardless of presentation.
    old = [prompt.splitlines() for prompt in previous]
    seen_premises = {lines[0].removeprefix("Premise: ").strip() for lines in old}
    seen_choices = {frozenset((lines[2][3:].strip(), lines[3][3:].strip())) for lines in old}
    overlap = set()
    output = []
    for i in range(1, 501):
        original, companion = by_id[i], by_id[i + 1000]
        if i == 381:  # Same premise, opposite labels in the pinned release.
            continue
        pair = matched_pair(original, companion)
        if (any(r["premise"].strip() in seen_premises for r in (original, companion))
                or frozenset(pair[0]["options"]) in seen_choices):
            overlap.add(i)
        else:
            output.extend(pair)
    if len(previous) != 100 or overlap != set(range(401, 501)):
        raise ValueError("Unexpected overlap with earlier COPA validation")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    if output.suffix != ".jsonl" or output.resolve() == EARLIER.resolve():
        parser.error("Choose a separate .jsonl file for the adapted data")
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = output.with_name("balanced-source.csv")
    rows = records(source_bytes(raw), earlier_prompts())
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    output.write_bytes(payload)
    meta = {
        "dataset": "Balanced COPA by Kavumba, Inoue, Heinzerling, Singh, Reisert and Inui",
        "card": CARD, "license": "CC BY 4.0",
        "terms": "https://creativecommons.org/licenses/by/4.0/",
        "source": URL, "source_file": raw.name, "source_sha256": SHA256,
        "earlier_copa_sha256": EARLIER_SHA256,
        "changes": ("Exclude pairs 401-500 (prior COPA) and 381 (identical premise). Trim "
                    "whitespace, align options and labels by text, format as independent "
                    "A/B prompts."),
        "usage": "Project evaluation only. Both answers must be correct for a pair to pass.",
        "pairs": len(rows) // 2, "items": len(rows), "output": output.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    output.with_suffix(".meta.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    print(f"{len(rows)} examples in {meta['pairs']} pairs. JSONL SHA-256 {meta['sha256']}")


if __name__ == "__main__":
    main()
