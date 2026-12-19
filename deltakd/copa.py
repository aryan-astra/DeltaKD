"""Prepare COPA validation as a local, evaluation-only retention check.

COPA by Roemmele, Bejan and Gordon (2011), SuperGLUE split by Wang et al.
(2019). The data retain their original terms. Do not commit the generated file.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://dl.fbaipublicfiles.com/glue/superglue/data/v2/COPA.zip"
# Independent checksum: tensorflow/datasets, tensorflow_datasets/url_checksums/super_glue.txt
SHA256 = "405906cddac74bc1e1ce8220f1107d1025b66a25ef10149d91b10bb30651125f"
SIZE = 43_986


def format_item(item: dict) -> dict[str, str]:
    direction = item["question"]
    label = item["label"]
    if direction not in ("cause", "effect") or type(label) is not int or label not in (0, 1):
        raise ValueError("Expected a labeled COPA cause or effect question")
    uid = f"copa-validation-{item['idx']:03d}"
    return {
        "id": uid,
        "group": uid,
        "field": "choice",
        "split": "validation",
        "benchmark": "copa",
        "prompt": (
            f"Premise: {item['premise']}\n"
            f"Which is the more plausible {direction} of the premise?\n"
            f"A. {item['choice1']}\nB. {item['choice2']}\n"
            "Answer with a single letter only (A or B)."
        ),
        "gold": "AB"[label],
    }


def validation_records(archive: bytes) -> list[dict[str, str]]:
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise ValueError("SuperGLUE v2 COPA archive SHA-256 mismatch")
    with ZipFile(io.BytesIO(archive)) as source:
        lines = source.read("COPA/val.jsonl").splitlines()
    items = [json.loads(line) for line in lines]
    if [item["idx"] for item in items] != list(range(100)):
        raise ValueError("Expected COPA validation indices 0 through 99 in order")
    return [format_item(item) for item in items]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    with urlopen(URL, timeout=30) as response:
        records = validation_records(response.read(SIZE + 1))
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"Wrote {len(records)} COPA validation examples to {output}")
    print(f"JSONL SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
