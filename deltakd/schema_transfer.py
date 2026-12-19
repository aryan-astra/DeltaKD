"""Offline adaptation of SGD and SGD-X, licensed CC BY-SA 4.0.

Rastogi et al. (AAAI 2020), https://arxiv.org/abs/1909.05855
Lee et al. (AAAI 2022), https://arxiv.org/abs/2110.06800

The release contains simulated dialogue outlines paraphrased by crowd workers.
Each retained user revision has one explicitly replaced field and one preserved
field. Pair two independent dialogues with the same service, intent and fields
but opposite revisions. This balances the field descriptions and their order.
Use only for the adapted diagnostic. This is not the official SGD task.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

REVISION = "e852981ae34990f4358979625854259302feaa78"
REPO = "google-research-datasets/dstc8-schema-guided-dialogue"
SOURCE = f"https://github.com/{REPO}/tree/{REVISION}"
RAW = f"https://raw.githubusercontent.com/{REPO}/{REVISION}"
FOLDER = Path("artifacts/schema/data")
STYLES = ("v1", "v5")
FILES = {"dev": 20, "test": 34}
# SHA-256 of sorted JSON {relative path: SHA-256 of file bytes}, no trailing LF.
DIGESTS = {
    "dev": "1ce28890cbefdb4b5a569d6599f5f64edbac217a856a50f02e998d5f7c7d05f9",
    "test": "c0ef3903d8a9aa987265f6ef68490cbdb76c822176904a86db0e1a81ccdf41a6",
}
LIMIT_PAIRS = 64
SENSITIVE = re.compile(
    r"@|\d{5}|\b(?:address|phone|email|contact|account|postcode|zipcode|password|"
    r"confirmation number|street|boulevard|avenue|road)\b", re.I,
)
DIGITS = "zero one two three four five six seven eight nine".split()
NUMERIC = re.compile(r"\d|\b(?:" + "|".join(DIGITS) + r")\b", re.I)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources(base, split):
    """Fetch release files only. Verify the entire split before parsing any JSON."""
    names = ["README.md", "LICENSE.txt", f"{split}/schema.json"]
    names.extend(f"sgd_x/data/{style}/{split}/schema.json" for style in STYLES)
    names.extend(f"{split}/dialogues_{i:03}.json" for i in range(1, FILES[split] + 1))

    def get(name):
        file = base / name
        if not file.exists():
            with urlopen(f"{RAW}/{name}", timeout=90) as response:
                data = response.read(10_000_000)
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as stream:
                stream.write(data)
        return name, sha(file.read_bytes())

    with ThreadPoolExecutor(max_workers=5) as pool:
        hashes = dict(pool.map(get, names))
    if sha(json.dumps(hashes, sort_keys=True).encode()) != DIGESTS[split]:
        raise ValueError(f"SGD source integrity failed for {split}. Inspect files in {base}.")
    return hashes


def clean(value):
    return " ".join(value.split())


def descriptions(base, split):
    """Official sgd_x/generate_sgdx_dialogues.py maps slots by schema index."""
    original = json.loads((base / split / "schema.json").read_bytes())
    result = defaultdict(dict)
    for style in STYLES:
        path = base / "sgd_x" / "data" / style / split / "schema.json"
        variants = {s["service_name"]: s for s in json.loads(path.read_bytes())}
        for service in original:
            name = service["service_name"]
            variant = variants[name + style[-1]]
            for slot, other in zip(service["slots"], variant["slots"], strict=True):
                if slot["is_categorical"] != other["is_categorical"]:
                    raise ValueError(f"Unexpected slot mapping in {name}")
                result[name, slot["name"]][style] = clean(other["description"])
    return result


def canonical(frame, intent):
    """Use the actual call, or explicit assistant confirmation, on each side."""
    if call := frame.get("service_call"):
        return call["parameters"] if call["method"] == intent else {}
    result = {}
    for act in frame["actions"]:
        if act["act"] == "CONFIRM":
            if len(act["canonical_values"]) != 1 or act["slot"] in result:
                return {}
            result[act["slot"]] = act["canonical_values"][0]
    return result


def mentioned(value, text):
    forms = [value]
    if value in "0123456789" and len(value) == 1:
        forms.append(DIGITS[int(value)])
    return any(re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", text, re.I) for x in forms)


def explicit_revision(field, current, request):
    """Exclude ambiguous pickup/dropoff dates and unmarked route directions."""
    value = current[field][0]
    if not mentioned(value, request):
        return False
    for kind in ("date", "time"):
        if kind in field and sum(kind in f for f in current) > 1:
            return False
    if field.startswith(("from_", "origin_", "to_", "destination_")):
        origin = field.startswith(("from_", "origin_"))
        cue = r"\b(?:from|origin is)" if origin else r"\b(?:to|for|towards?|destination is)"
        return bool(re.search(cue + r"\s+" + re.escape(value) + r"(?!\w)", request, re.I))
    return True


def singleton(values):
    return (len(values) == 1 and 0 < len(clean(values[0])) <= 60
            and clean(values[0]).casefold() not in {"none", "dontcare", "dont care", "any"})


def candidates(dialogue, schema):
    """Require agreement of consecutive user states, INFORM and assistant records."""
    turns = dialogue["turns"]
    for i in range(2, len(turns) - 1, 2):
        block = turns[i - 2:i + 2]
        if ([t["speaker"] for t in block] != ["USER", "SYSTEM", "USER", "SYSTEM"]
                or any(len(t["frames"]) != 1 for t in block)):
            continue
        first, before, user, after = [t["frames"][0] for t in block]
        service = user["service"]
        intent = user["state"]["active_intent"]
        if (service.startswith(("Banks_", "Payment_", "Messaging_"))
                or not all(f["service"] == service for f in (first, before, after))
                or intent == "NONE" or first["state"]["active_intent"] != intent):
            continue
        previous = first["state"]["slot_values"]
        current = user["state"]["slot_values"]
        if previous.keys() != current.keys() or len(previous) < 2:
            continue
        edits = [f for f in previous if previous[f] != current[f]]
        informs = [a for a in user["actions"] if a["act"] == "INFORM"]
        if len(edits) != 1 or len(informs) != 1 or informs[0]["slot"] != edits[0]:
            continue
        changed = edits[0]
        # The later assistant frame and the current state verify labels only.
        # No text or value from either is rendered in the prompts.
        old, new = canonical(before, intent), canonical(after, intent)
        assistant, request = (clean(t["utterance"]) for t in block[1:3])
        if (changed not in old or changed not in new
                or clean(old[changed]).casefold() == clean(new[changed]).casefold()
                or not all(singleton(v) for v in (previous[changed], current[changed]))
                or informs[0]["canonical_values"] != [new[changed]]
                or informs[0]["values"] != current[changed]
                or not explicit_revision(changed, current, request)
                or max(len(assistant), len(request)) > 240
                or SENSITIVE.search(assistant + " " + request)):
            continue
        for kept in sorted(previous):
            if (kept == changed or kept not in old or old[kept] != new.get(kept)
                    or not singleton(previous[kept])):
                continue
            fields = sorted((changed, kept))
            prior = {f: clean(previous[f][0]) for f in fields}
            labels = [schema[service, f][s].casefold() for f in fields for s in STYLES]
            if (len(set(labels)) != 4 or not all(labels)
                    or len({v.casefold() for v in (*prior.values(), current[changed][0])}) != 3
                    or any(SENSITIVE.search(v) for v in prior.values())):
                continue
            yield {
                "group": dialogue["dialogue_id"], "turn": i, "service": service,
                "intent": intent, "changed": changed, "kept": kept, "prior": prior,
                "assistant": assistant, "request": request,
            }


def reciprocal(items, split):
    """Greedy seeded edge matching. Never reuse a dialogue or a request."""
    buckets = defaultdict(list)
    for item in items:
        key = item["service"], item["intent"], item["changed"], item["kept"]
        buckets[key].append(item)
    edges = []
    for (service, intent, a, b), left in buckets.items():
        if a >= b:
            continue
        for x in left:
            for y in buckets.get((service, intent, b, a), ()):
                if x["group"] == y["group"] or x["request"].casefold() == y["request"].casefold():
                    continue
                key = [2028, split, service, intent, a, b, x["group"], x["turn"],
                       y["group"], y["turn"]]
                edges.append((sha(json.dumps(key).encode()), x, y))
    groups, requests, pairs = set(), set(), []
    for digest, x, y in sorted(edges, key=lambda e: e[0]):
        names = {x["group"], y["group"]}
        texts = {x["request"].casefold(), y["request"].casefold()}
        if groups & names or requests & texts:
            continue
        groups.update(names)
        requests.update(texts)
        pairs.append((digest[:16], x, y))
        if len(pairs) == LIMIT_PAIRS:
            break
    return pairs


def prompts(item, schema, split, pair):
    service, group = item["service"], item["group"]
    for style in STYLES:
        labels = {f: schema[service, f][style] for f in sorted(item["prior"])}
        facts = "\n".join(f"{labels[f]}: {item['prior'][f]}" for f in labels)
        for field in labels:
            action = "change" if field == item["changed"] else "keep"
            for order, options in enumerate((["keep", "change"], ["change", "keep"])):
                prompt = (
                    f"Previous values:\n{facts}\nAssistant: {item['assistant']}\n"
                    f"User: {item['request']}\n"
                    f"What should happen to the previous value for this field?\n{labels[field]}\n"
                    f"A) {options[0]}\nB) {options[1]}\nWhich is correct? Answer A or B only."
                )
                yield {
                    "benchmark": "schema", "split": split,
                    "id": f"sgd-{split}-{group}-{field}-{style}-{order}",
                    "matched_pair": pair, "group": group, "turn": item["turn"],
                    "service": service, "intent": item["intent"], "field": field,
                    "description": labels[field], "style": style, "action": action,
                    "order": order, "options": options, "prompt": prompt,
                    "gold": "AB"[options.index(action)],
                }


def numeric_cue(pairs):
    """Cheap value-type shortcut using only the request and each old value."""
    correct, complete = 0, 0
    for _, x, y in pairs:
        for item in (x, y):
            numeric = bool(NUMERIC.search(item["request"]))
            guesses = {f for f, v in item["prior"].items() if bool(NUMERIC.search(v)) == numeric}
            complete += guesses == {item["changed"]}
            correct += 4 * ((item["changed"] in guesses) + (item["kept"] not in guesses))
    return {
        "correct_items": correct, "complete_groups": complete,
        "rule": ("Predict change if request and prior field value both contain or both lack "
                 "a digit or English number word zero through nine. Otherwise predict keep."),
    }


def build(base, split, schema):
    eligible, seen = [], set()
    for n in range(1, FILES[split] + 1):
        path = base / split / f"dialogues_{n:03}.json"
        for dialogue in json.loads(path.read_bytes()):
            group = dialogue["dialogue_id"]
            if group in seen:
                raise ValueError(f"Duplicate dialogue {group}")
            seen.add(group)
            # The public documentation example was viewed during benchmark research.
            if split == "test" and group == "1_00000":
                continue
            eligible.extend(candidates(dialogue, schema))
    pairs = reciprocal(eligible, split)
    rows = [r for pair, x, y in pairs for item in (x, y)
            for r in prompts(item, schema, split, pair)]
    if not pairs or len({r["id"] for r in rows}) != 16 * len(pairs):
        raise ValueError("Empty or incomplete paired sample")
    stats = {
        "source_dialogues": len(seen),
        "eligible_dialogues": len({item["group"] for item in eligible}),
        "matched_pairs": len(pairs), "groups": len(pairs) * 2, "items": len(rows),
        "pairs_by_service": dict(sorted(Counter(x["service"] for _, x, _ in pairs).items())),
        "numeric_cue": numeric_cue(pairs),
    }
    return rows, stats


def prepare(folder, split):
    base = folder / "source"
    converter = sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    if split == "test":
        dev = json.loads((folder / "dev.meta.json").read_bytes())
        if (dev["converter_sha256"] != converter or dev["source_digest"] != DIGESTS["dev"]
                or dev["sha256"] != sha((folder / "dev.jsonl").read_bytes())):
            raise ValueError("Verify this converter on dev before preparing test")
    hashes = sources(base, split)
    rows, stats = build(base, split, descriptions(base, split))
    output = folder / ("dev.jsonl" if split == "dev" else "heldout.jsonl")
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    metadata = {
        **stats, "split": split, "output": output.name, "sha256": sha(payload),
        "created_utc": datetime.now(timezone.utc).isoformat(), "converter_sha256": converter,
        "dataset": "Google SGD (Rastogi et al., 2020) and SGD-X (Lee et al., 2022)",
        "papers": ["https://arxiv.org/abs/1909.05855", "https://arxiv.org/abs/2110.06800"],
        "source": SOURCE, "revision": REVISION, "source_digest": DIGESTS[split],
        "source_files_sha256": hashes, "source_license_file": "source/LICENSE.txt",
        "license": "CC BY-SA 4.0", "terms": "https://creativecommons.org/licenses/by-sa/4.0/",
        "changes": ("Sample reciprocal same-service revisions, omit other fields and context, "
                    "normalize whitespace, render v1/v5 descriptions as keep/change questions "
                    "in both answer orders. Exclude test dialogue 1_00000 viewed in research."),
        "limitations": ("Human paraphrases of simulated outlines. Field descriptions vary, "
                        "user wording stays fixed. Explicit edits can be solved by recognizing "
                        "value types. No indirect dependencies or free-form generation measured."),
    }
    with output.open("xb") as stream:
        stream.write(payload)
    with output.with_suffix(".meta.json").open("xb") as stream:
        stream.write((json.dumps(metadata, indent=2) + "\n").encode())
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=FILES, required=True)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    meta = prepare(args.folder, args.split)
    print(json.dumps({k: v for k, v in meta.items() if k != "source_files_sha256"}, indent=2))


if __name__ == "__main__":
    main()
