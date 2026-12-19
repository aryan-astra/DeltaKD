"""Lock the pilot's model inventory, then verify the held-out run against it."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .audit import audit

INPUTS = {
    "development": "63ae23550b3b7e90152647874fef91001b16fba50eee57e192bdbaefa10506d1",
    "evaluation": "500569a9efa109743f5dca7f7cf05b3fa04f2310067ae420089af6e76581ab1e",
}
REPLICATED = ("sft", "delta", "distances", "shuffled")
SINGLE = ("teacher", "base", "labels", "features", "soft", "worst", "focused")
EXPECTED = {(s, m) for s in (17, 42, 73) for m in REPLICATED} | {(42, m) for m in SINGLE}


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf8"))


def _inventory(folder, frozen):
    models, orders, initial = {}, {}, {}
    for path in sorted(folder.rglob("manifest.json")):
        if not frozen and folder / "final" in path.parents:
            continue
        meta = _load(path)
        cfg = meta["config"]
        method, seed = cfg["method"], cfg["seed"]
        key = f"{seed}/{method}"
        if key in models or not meta["completed"] or not (path.parent / "predictions.jsonl").is_file():
            raise ValueError(f"Duplicate or incomplete run {key}")
        if meta["train_rows"] != (0 if frozen else 2160) or meta["eval_rows"] != (1188 if frozen else 608):
            raise ValueError(f"Wrong split for {key}")
        digest = None
        if method not in ("base", "teacher"):
            if frozen:
                if meta.get("steps") or not cfg["adapter"]:
                    raise ValueError(f"Expected a frozen adapter for {key}")
                digest = meta["adapter_sha256"]
            else:
                if meta["steps"] != 180 or meta["skipped"] or cfg["adapter"]:
                    raise ValueError(f"Unexpected training budget for {key}")
                steps = [json.loads(line) for line in
                         path.with_name("steps.jsonl").read_text(encoding="utf8").splitlines()]
                order = [r["ids"] for r in steps]
                first = steps[0].get("mean_ce", steps[0]["ce"])
                if order != orders.setdefault(seed, order) or not math.isclose(
                        first, initial.setdefault(seed, first), rel_tol=1e-5, abs_tol=1e-6):
                    raise ValueError(f"Unmatched training order or initial predictions for {key}")
                digest = _sha(path.parent / "adapter" / "adapter_model.safetensors")
        models[key] = dict(model=meta["model"], revision=meta["revision"], adapter_sha256=digest,
                           layer=cfg["layer"], eval_batch=cfg["eval_batch"])
    if set(models) != {f"{s}/{m}" for s, m in EXPECTED}:
        raise ValueError("Incomplete or unexpected set of pilot arms")
    return models


def verify(root, final=False):
    data, runs = root / "data", root / "results"
    inputs = {k: _sha(data / f"{k}.jsonl") for k in INPUTS}
    if inputs != INPUTS:
        raise ValueError("Input bytes differ from the evaluation protocol")
    lock = root / "report" / "frozen.json"
    if final and not lock.exists():
        raise ValueError("Missing pre-evaluation model inventory")
    if not final and (runs / "final").exists():
        raise ValueError("Cannot freeze after evaluation")
    checks = audit(runs, data)
    if checks["rows"] != 2160 + len(EXPECTED) * (608 + (1188 if final else 0)):
        raise ValueError("Unexpected prediction count")
    if final:
        inventory = _inventory(runs / "final", True)
        if (_load(lock) != dict(inputs=inputs, models=inventory)
                or inventory != _inventory(runs, False)):
            raise ValueError("Evaluated weights differ from the frozen inventory")
    else:
        inventory = _inventory(runs, False)
        lock.parent.mkdir(parents=True, exist_ok=True)
        expected = dict(inputs=inputs, models=inventory)
        if lock.exists():
            if _load(lock) != expected:
                raise ValueError("Frozen inventory changed")
        else:
            with lock.open("x", encoding="utf8") as f:
                json.dump(expected, f, indent=2, sort_keys=True)
                f.write("\n")
    print(f"Verified {len(inventory)} models and {checks['rows']} predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--verify-final", action="store_true")
    options = parser.parse_args()
    verify(options.root, options.verify_final)
