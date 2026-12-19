"""Build separate development and locked evaluation inputs. No model required."""

import argparse
import hashlib
import json
from pathlib import Path

from .schedules import generate


def write_rows(path, rows):
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    raw = payload.encode("utf8")
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError(f"Refusing to overwrite different input at {path}")
    path.write_bytes(raw)
    print(path, len(rows), hashlib.sha256(raw).hexdigest())


def build(folder):
    schedules = generate()
    dev = [r for r in schedules if r["split"] != "test"]
    frozen = [r for r in schedules if r["split"] == "test"]
    for filename, destination in (("mw_validation", dev), ("mw", frozen), ("copa", frozen)):
        path = folder / (filename + ".jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not rows or any(r["split"] == "train" for r in rows):
            raise ValueError(f"Unexpected data from {path}")
        destination.extend(rows)
    for key in ("group", "id"):
        if {(r["benchmark"], r[key]) for r in dev} & {(r["benchmark"], r[key]) for r in frozen}:
            raise ValueError(f"Development and evaluation overlap on {key}")
    write_rows(folder / "development.jsonl", dev)
    write_rows(folder / "evaluation.jsonl", frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("artifacts/data"))
    build(parser.parse_args().folder)
