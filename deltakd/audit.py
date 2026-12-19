"""Audit DeltaKD run files against the original question sets without loading a model."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from .metrics import summarize


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path):
    with path.open(encoding="utf-8-sig") as fp:
        rows = [json.loads(line) for line in fp if line.strip()]
    _require(rows and all(isinstance(r, dict) for r in rows), "empty or malformed JSONL")
    return rows


def _panels(rows):
    panels = defaultdict(list)
    seen = set()
    for row in rows:
        _require(row["id"] not in seen, "duplicate question id")
        seen.add(row["id"])
        panels[row["benchmark"], row["split"]].append(row)
    return panels


def _datasets(folder):
    datasets = {}
    groups = {}
    for name in ("development", "evaluation"):
        path = folder / (name + ".jsonl")
        if not path.is_file():
            continue
        rows = _read(path)
        for (benchmark, split), panel in _panels(rows).items():
            summarize(panel)  # Also enforces exact schedule cell coverage.
            for row in panel:
                key = (benchmark, row["group"])
                _require(groups.setdefault(key, (name, split)) == (name, split),
                         "question group crosses splits")
                _require(isinstance(row["prompt"], str) and row["prompt"], "bad input prompt")
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        datasets[name] = (digest, {r["id"]: r for r in rows})
    _require(datasets, "no question files found")
    return datasets


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _check_prediction(row, original):
    _require(all(key in row and type(row[key]) is type(value) and row[key] == value
                 for key, value in original.items()), "source question or label mismatch")
    logits, p = row["logits"], row["p_a"]
    _require(isinstance(logits, list) and len(logits) == 2 and all(map(_finite, logits)),
             "invalid logits")
    _require(_finite(p) and 0 <= p <= 1, "invalid probability")
    a, b = logits
    _require(row["pred"] == ("A" if a >= b else "B"), "prediction disagrees with argmax")
    # Subtract the larger logit before exponentiating, including for extreme scores.
    x, y = math.exp(a - max(logits)), math.exp(b - max(logits))
    error = abs(p - x / (x + y))
    _require(error <= 1e-5, "probability disagrees with logits")
    return error


def _steps(path, train, manifest):
    if not path.exists():
        _require(not manifest.get("steps"), "missing step log")
        return 0, 0
    records = _read(path)
    config = manifest.get("config", {})
    order = [("linked", "keep"), ("linked", "move"), ("fixed", "keep"), ("fixed", "move")]
    seen = set()
    epoch = 1
    skipped = 0
    size = len(train)
    for n, record in enumerate(records, 1):
        _require(record["step"] == n, "nonsequential training step")
        if len(seen) == size:
            epoch += 1
            seen.clear()
        _require(record["epoch"] == epoch, "incorrect epoch or incomplete coverage")
        ids = record["ids"]
        _require(isinstance(ids, list) and ids and len(ids) % 4 == 0 and
                 all(type(i) is int and 0 <= i < size for i in ids), "invalid training indices")
        _require(len(set(ids)) == len(ids) and not seen.intersection(ids), "repeated training row")
        if "quartets" in config:
            _require(len(ids) == min(4 * config["quartets"], size - len(seen)), "bad batch size")
        seen.update(ids)
        for start in range(0, len(ids), 4):
            block = [train[i] for i in ids[start:start + 4]]
            _require(len({(r["group"], r["field"]) for r in block}) == 1 and
                     [(r["rule"], r["action"]) for r in block] == order,
                     "broken training quartet")
        _require(type(record["skipped"]) is bool, "missing skipped status")
        skipped += record["skipped"]
        for key in ("loss", "ce", "auxiliary", "lr", "elapsed_s", "gradient_norm"):
            if key == "gradient_norm" and record["skipped"] and record[key] is None:
                continue
            _require(_finite(record[key]), "nonfinite training log")
        if "weight" in config:
            expected = record["ce"] + config["weight"] * record["auxiliary"]
            _require(math.isclose(record["loss"], expected, rel_tol=1e-5, abs_tol=1e-6),
                     "training loss components disagree")
    _require(len(seen) == size and epoch == config.get("epochs", epoch), "incomplete training")
    _require(len(records) == manifest.get("steps", len(records)) and skipped < len(records)
             and skipped == manifest.get("skipped", skipped), "step count mismatch")
    return len(records), skipped


def _check_normalizer(method, manifest, train, digest, signal_files):
    """Check the scale against matched teacher runs, independently of training code."""
    if method not in ("delta", "shuffled", "focused", "distances"):
        return
    layer = manifest.get("config", {}).get("layer")
    for path in signal_files:
        metadata = path.with_name("manifest.json")
        if metadata.exists():
            teacher = json.loads(metadata.read_text(encoding="utf-8-sig"))
            if teacher.get("hash", digest) != digest:
                continue
            if layer is not None and teacher.get("config", {}).get("layer", layer) != layer:
                continue
        signals = _read(path)
        expected = {(r["group"], r["field"]) for r in train}
        _require(len(signals) == len(expected) and
                 {(r["group"], r["field"]) for r in signals} == expected,
                 "teacher signal coverage mismatch")
        squares = []
        for row in signals:
            a, b = row["linked"], row["fixed"]
            _require(_finite(a) and _finite(b), "nonfinite teacher distances")
            # Shuffling preserves the RMS of the signed linked-minus-fixed gaps.
            values = (a, b) if method == "distances" else (a - b,)
            squares.extend(x * x for x in values)
        scale = max(0.01, math.sqrt(math.fsum(squares) / len(squares)))
        recorded = manifest.get("normalizer")
        _require(_finite(recorded) and math.isclose(recorded, scale, rel_tol=1e-5, abs_tol=1e-7),
                 f"training normalizer mismatch (expected {scale:.9g})")


def _run(path, datasets, seen, signal_files=()):
    rows = _read(path)
    panels = _panels(rows)
    manifest_path = path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.exists() else {}
    _require(manifest.get("completed", True) is True, "incomplete run")
    config = manifest.get("config", {})
    method, seed = rows[0]["method"], rows[0]["seed"]
    _require(isinstance(method, str) and method and type(seed) is int and
             config.get("method", method) == method and config.get("seed", seed) == seed,
             "run metadata mismatch")
    ids = {r["id"] for r in rows}
    matches = [(name, digest, source) for name, (digest, source) in datasets.items()
               if manifest.get("hash", digest) == digest and ids <= source.keys()]
    _require(len(matches) == 1, "cannot uniquely match dataset hash and question ids")
    name, digest, source = matches[0]
    train = [r for r in source.values() if r["split"] == "train" and r["benchmark"] == "schedule"]
    splits = config.get("split", {s for _, s in panels})
    expected = {r["id"] for r in source.values() if r["split"] in splits and r["split"] != "train"}
    _require(expected and len(expected) == manifest.get("eval_rows", len(expected))
             and len(train) == manifest.get("train_rows", len(train)), "manifest row count mismatch")
    if "teacher_cache_s" in manifest or (not manifest and ("schedule", "train") in panels):
        expected.update(r["id"] for r in train)
    _require(ids == expected, "incomplete or unexpected prediction coverage")

    max_error = 0.0
    for row in rows:
        _require((row["method"], row["seed"]) == (method, seed), "mixed methods or seeds")
        key = (method, seed, row["id"])
        _require(key not in seen, "duplicate prediction across runs")
        seen.add(key)
        max_error = max(max_error, _check_prediction(row, source[row["id"]]))
    steps, skipped = _steps(path.with_name("steps.jsonl"), train, manifest)
    if steps and manifest:
        _check_normalizer(method, manifest, train, digest, signal_files)
    scores = []
    for panel in panels.values():
        stats = summarize(panel)
        scores.append({key: stats[key] for key in ("benchmark", "split", "n", "groups", "primary")})
    return dict(dataset=name, dataset_hash=digest, manifest_hash_checked="hash" in manifest,
                predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                seed=seed, rows=len(rows), max_probability_error=max_error, steps=steps,
                skipped=skipped, scores=scores)


def audit(source, data):
    """Raise ValueError on mismatches. Return only fingerprints and aggregate results."""
    datasets = _datasets(Path(data))
    signal_files = sorted(Path(source).rglob("signals.jsonl"))
    runs, seen = [], set()
    for i, path in enumerate(sorted(Path(source).rglob("predictions.jsonl")), 1):
        try:
            runs.append(_run(path, datasets, seen, signal_files))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"run {i}: {exc}") from exc
    _require(runs, "no predictions found")
    return dict(ok=True, runs=runs, rows=len(seen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.input, args.data)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Verified {len(report['runs'])} runs and {report['rows']} predictions")


if __name__ == "__main__":
    main()
