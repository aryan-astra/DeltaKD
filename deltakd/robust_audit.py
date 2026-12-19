"""Freeze the paired-style training inventory, then verify held-out inference offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import pstdev

from .audit import _check_prediction, _finite, _read, _require, _steps
from .freeze import _load, _sha


INPUTS = {
    "development": "d1275adec2c6c534df8e05f2c8b0b72f16399c5ff77f5f6d861fccf0fe8eeb3b",
    "mirrored": "65c78eed64c81f9b670f03612cc55aaf44ff22bfad6edcb03de344caade7a088",
    "heldout": "6b175cd83d6da7c45534e8c9bafe92c515dbeb148c2b91d38a3a669ebae22aba",
}
METHODS = ("plain", "mirror", "consistency", "bridge", "permuted")
SEEDS = (17, 42, 73)
STUDENT = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
TEACHER = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
TRAIN, VALIDATION, HELDOUT = 2304, 384, 6244


def _dataset(folder, name):
    path = folder / f"{name}.jsonl"
    _require(_sha(path) == INPUTS[name], f"Input bytes changed for {name}")
    rows = _read(path)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    train = [r for r in rows if r["split"] == "train"]
    evaluation = [r for r in rows if r["split"] != "train"]
    counts = (0, HELDOUT) if name == "heldout" else (TRAIN, VALIDATION)
    _require((len(train), len(evaluation)) == counts, "Wrong split sizes")
    return digest, train, evaluation


def _predictions(folder, meta, dataset):
    digest, train, evaluation = dataset
    cfg = meta["config"]
    teacher = cfg["method"] == "teacher"
    _require(meta["completed"] is True and meta["hash"] == digest, "Bad manifest or input hash")
    _require((meta["model"], meta["revision"]) == (TEACHER if teacher else STUDENT),
             "Wrong model or revision")
    _require((meta["train_rows"], meta["eval_rows"]) == (len(train), len(evaluation)),
             "Manifest row counts disagree")
    expected = train + evaluation if teacher else evaluation
    source = {r["id"]: r for r in expected}
    rows = _read(folder / "predictions.jsonl")
    _require(len(rows) == len(expected) == len(source), "Missing or extra predictions")
    for row in rows:
        original = source.pop(row["id"], None)
        _require(original is not None, "Unexpected or duplicate prediction ID")
        _require(row["method"] == cfg["method"] and type(row["seed"]) is int
                 and row["seed"] == cfg["seed"], "Mixed prediction method or seed")
        _check_prediction(row, original)
    return len(rows)


def _signals(path, train):
    relative = {}
    for signal in _read(path):
        key = signal["group"], signal["field"]
        _require(key not in relative, "Repeated teacher signal")
        a, b, delta = signal["linked"], signal["fixed"], signal["delta"]
        _require(all(_finite(x) for x in (a, b, delta))
                 and math.isclose(a - b, delta, rel_tol=1e-5, abs_tol=1e-6),
                 "Invalid teacher distance or delta")
        value = signal["relative"]
        _require(_finite(value) and 0 <= value <= math.sqrt(2) + 1e-6,
                 "Invalid relative teacher effect")
        relative[key] = value
    keys = [(r["group"], r["field"]) for r in train[::4]]
    _require(set(keys) == relative.keys(), "Missing or unknown teacher signals")
    means = [(relative[a] + relative[b]) / 2 for a, b in zip(keys[::2], keys[1::2], strict=True)]
    return max(0.1, pstdev(means))


def _permutation(path, train):
    permutation = _load(path)
    # One donor supplies both wordings of a field. Only the first wording's
    # original position is needed because the second reverses its choices.
    strata = [
        (a["field"], a["family"], b["family"], a["options"].index(a["original"]))
        for a, b in zip(train[::8], train[4::8], strict=True)
    ]
    _require(isinstance(permutation, list) and all(type(x) is int for x in permutation)
             and sorted(permutation) == list(range(len(strata))), "Not a block permutation")
    for i, donor in enumerate(permutation):
        _require(i != donor and strata[i] == strata[donor],
                 "Fixed point or wrong permutation stratum")


def _training(folder, meta, train, scale):
    cfg = meta["config"]
    uses_teacher = cfg["method"] in ("bridge", "permuted")
    _require(cfg["epochs"] == 1 and cfg["quartets"] == 4 and cfg["adapter"] is None
             and meta["steps"] == TRAIN // 16 and meta["skipped"] == 0,
             "Unexpected training budget or adapter")
    _require(math.isclose(meta["normalizer"], scale if uses_teacher else 1.0, rel_tol=1e-5),
             "Wrong teacher signal normalizer")
    log = folder / "steps.jsonl"
    _steps(log, train, meta)  # Verifies full coverage, quartet order and loss decomposition.
    steps = _read(log)
    for step in steps:
        js, kd = step["aligned_js"], step["relative_loss"]
        _require(_finite(js) and _finite(kd) and (uses_teacher or kd == 0)
                 and (uses_teacher or cfg["method"] == "consistency" or js == 0)
                 and math.isclose(step["auxiliary"], 10 * js + kd, rel_tol=1e-5, abs_tol=1e-6)
                 and step["mean_ce"] == step["ce"] and step["lr"] == cfg["lr"],
                 "Mismatched loss components or learning rate")
        ids = step["ids"]
        for start in (0, 8):
            first = ids[start]
            _require(first % 8 == 0 and ids[start:start + 8] == list(range(first, first + 8)),
                     "Broken pair of wording quartets")
    permutation = folder / "permutation.json"
    if cfg["method"] == "permuted":
        _permutation(permutation, train)
    else:
        _require(not permutation.exists(), "Unexpected permutation")
    return [step["ids"] for step in steps], steps[0]["ce"]


def _folders(results, final):
    root = results / "final" if final else results
    if final:
        _require(not any(root.rglob("steps.jsonl")), "Unexpected training logs during inference")
    folders = {}
    parents = set()
    for path in sorted(root.rglob("manifest.json")):
        if not final and results / "final" in path.parents:
            continue
        meta = _load(path)
        cfg = meta["config"]
        key = cfg["seed"], cfg["method"]
        _require(type(key[0]) is int and key not in folders, "Duplicate or invalid run")
        folders[key] = path.parent, meta
        parents.add(path.parent)
    for path in root.rglob("predictions.jsonl"):
        if final or results / "final" not in path.parents:
            _require(path.parent in parents, "Predictions without a manifest")
    expected = {(s, m) for s in SEEDS for m in METHODS}
    if not final:
        expected.add((42, "teacher"))
    _require(folders.keys() == expected, "Missing or unexpected run")
    return folders


def _model(meta, digest):
    cfg = meta["config"]
    return dict(model=meta["model"], revision=meta["revision"], adapter_sha256=digest,
                layer=cfg["layer"], eval_batch=cfg["eval_batch"])


def _inventory(results, development, mirrored):
    folders = _folders(results, final=False)
    teacher, meta = folders.pop((42, "teacher"))
    _require(teacher == results / "teacher" and not meta.get("steps")
             and not meta["config"]["adapter"] and not (teacher / "steps.jsonl").exists(),
             "Wrong teacher run")
    count = _predictions(teacher, meta, mirrored)
    scale = _signals(teacher / "signals.jsonl", mirrored[1])
    inventory = {"inputs": INPUTS, "models": {}, "training": {}}
    inventory["teacher"] = {
        name: _sha(teacher / name)
        for name in ("manifest.json", "predictions.jsonl", "signals.jsonl")
    }
    reference = folders[SEEDS[0], "mirror"][1]["config"]
    for seed in SEEDS:
        orders, initial = {}, {}
        for method in METHODS:
            folder, run = folders[seed, method]
            cfg = run["config"]
            key = f"{seed}/{method}"
            dataset = development if method == "plain" else mirrored
            count += _predictions(folder, run, dataset)
            _require(cfg["layer"] == meta["config"]["layer"]
                     and all(cfg[k] == reference[k] for k in ("lr", "weight", "eval_batch"))
                     and cfg["weight"] > 0 and cfg["lr"] > 0, "Mismatched training settings")
            orders[method], initial[method] = _training(folder, run, dataset[1], scale)
            weights = folder / "adapter" / "adapter_model.safetensors"
            _require(weights.stat().st_size > 0, "Empty adapter")
            inventory["models"][key] = _model(run, _sha(weights))
            files = ["manifest.json", "predictions.jsonl", "steps.jsonl"]
            if method == "permuted":
                files.append("permutation.json")
            inventory["training"][key] = {name: _sha(folder / name) for name in files}
        for method in METHODS:
            _require(orders[method] == orders["mirror"], "Mismatched training order")
            # Compare unregularized CE, since the auxiliary losses differ by design.
            same = math.isclose(initial[method], initial["mirror"], rel_tol=1e-5, abs_tol=1e-6)
            _require(same == (method != "plain"), "Mismatched initial cross-entropy")
    return inventory, count


def _heldout(results, dataset, models):
    count = 0
    for (seed, method), (folder, meta) in _folders(results, final=True).items():
        cfg = meta["config"]
        _require(cfg["adapter"] and not meta.get("steps") and not meta.get("skipped")
                 and "training_s" not in meta, "Expected frozen inference only")
        model = _model(meta, meta["adapter_sha256"])
        _require(model == models[f"{seed}/{method}"], "Final model differs from frozen adapter")
        count += _predictions(folder, meta, dataset)
    return count


def verify(root, final=False):
    root = Path(root)
    lock = root / "report" / "frozen.json"
    data, results = root / "data", root / "results"
    if final:
        _require(lock.is_file(), "Missing pre-evaluation inventory")
    else:
        _require(not (results / "final").exists(), "Cannot freeze after evaluation")
    inventory, count = _inventory(
        results, _dataset(data, "development"), _dataset(data, "mirrored")
    )
    if lock.exists():
        _require(_load(lock) == inventory, "Frozen training inventory changed")
    if final:
        count += _heldout(results, _dataset(data, "heldout"), inventory["models"])
    else:
        # Held-out input can be assembled later. Its exact digest is already fixed.
        if (data / "heldout.jsonl").exists():
            _dataset(data, "heldout")
        if not lock.exists():
            lock.parent.mkdir(parents=True, exist_ok=True)
            with lock.open("x", encoding="utf8") as f:
                json.dump(inventory, f, indent=2, sort_keys=True)
                f.write("\n")
    return {"models": len(inventory["models"]), "predictions": count}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/robust"))
    parser.add_argument("--final", action="store_true")
    options = parser.parse_args(argv)
    try:
        report = verify(options.root, options.final)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Verified {report['models']} adapters and {report['predictions']} predictions")


if __name__ == "__main__":
    main()
