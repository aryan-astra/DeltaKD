"""Audited scoring for the frozen rule reader and the original direct system."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from scripts import readout as rt

from .audit import _read, _require
from .executor import parse
from .freeze import _load
from .policy_data import encode_cases
from .report import _write_csv
from .robust_audit import _dataset, _model, _predictions
from .robust_report import _CELLS, _bootstrap, _mean, _score

HASH = "bc7c113ce3f72f5927bba095c44dca46a9c2635cdb8da46be629ddda9163905b"
ARMS = {"student": (42,), "teacher": (42,), **dict.fromkeys(rt.METHODS, rt.SEEDS)}
KEYS = {f"{m}_{s}" if m in rt.METHODS else m: (m, s)
        for m, seeds in ARMS.items() for s in seeds}
CONTRASTS = [("matched", m) for m in ("plain", "labels", "mismatch", "self")] + [
    ("labels", m) for m in ("plain", "student", "teacher")]


def verify_rows(rows, inputs):
    _require(len(rows) == len(inputs), "Incomplete margin file")
    results = {}
    for record, query in zip(rows, inputs, strict=True):
        key, margins = record["key"], record["margins"]
        _require(key == query["key"] and key not in results, "Unmatched key")
        _require(margins.keys() == KEYS.keys() and all(
            type(v) in (int, float) and math.isfinite(v) for v in margins.values()),
            "Invalid model margin")
        results[key] = margins
    return results


def verify(root):
    fit = root / "results/fit_rules"
    weights = rt.digest(fit / "heads.safetensors")
    for stage, filename in (("fit", "train"), ("score", "queries")):
        data = root / f"data/{filename}.jsonl"
        inputs = rt.inputs(data, stage)
        run = root / f"results/{stage}_rules"
        meta = _load(run / "manifest.json")
        _require((meta["stage"], meta["rows"]) == (stage, len(inputs))
                 and meta["input_sha256"] == rt.digest(data)
                 and meta["script_sha256"] == rt.digest(Path(rt.__file__))
                 and meta["features_sha256"] == rt.digest(run / "features.safetensors")
                 and meta["predictions_sha256"] == rt.digest(run / "predictions.jsonl")
                 and meta["weights_sha256"] == weights, "Readout provenance mismatch")
        for role, spec in (("teacher", rt.TEACHER), ("student", rt.STUDENT)):
            model = meta[role]
            _require((model["name"], model["revision"]) == spec and model["layer"] == rt.LAYER
                     and len(model["tokens"]) == len(inputs), "Changed frozen model")
        results = verify_rows(_read(run / "predictions.jsonl"), inputs)
        if stage == "fit":
            steps = _read(run / "steps.jsonl")
            expected = [(s, m, i) for s in rt.SEEDS for m in rt.METHODS
                        for i in range(1, rt.STEPS + 1)]
            _require([(r["seed"], r["method"], r["step"]) for r in steps] == expected,
                     "Missing training updates")
            for row in steps:
                _require(math.isfinite(row["grad_norm"]) and math.isfinite(row["loss"])
                         and math.isclose(row["loss"], row["bce"] + 0.25 * row["alignment"],
                                          abs_tol=1e-6), "Bad objective")
            for s in rt.SEEDS:
                perm = rt.derange([r["family"] for r in inputs[::2]], s)
                _require(perm == meta["heads"][f"mismatch_{s}"]["permutation"], "Wrong mapping")
    return inputs, results


def directs(source, dataset, frozen):
    direct = {}
    for seed in rt.SEEDS:
        folder = source / f"plain_plain_{seed}"
        meta = _load(folder / "manifest.json")
        _require(meta["config"]["method"] == "plain" and meta["config"]["seed"] == seed
                 and _model(meta, meta["adapter_sha256"]) == frozen[f"{seed}/plain"]
                 and not meta.get("steps"), "Wrong baseline")
        _predictions(folder, meta, dataset)
        direct["plain", seed] = {r["id"]: r["pred"] for r in _read(folder / "predictions.jsonl")
                                 if r["benchmark"] == "schedule"}
    return direct


def decide(group, prompt, results):
    state = parse(prompt)
    uid = hashlib.sha256((group + "\n" + state.policy).encode()).hexdigest()
    return uid, {KEYS[k]: state.answer(v >= 0) for k, v in results[uid].items()}


def panels(split, questions, results, direct, writer):
    by_group, groups = defaultdict(dict), {}
    hits = defaultdict(dict)
    for row in questions:
        group, uid = row["group"], row["id"]
        family = row["family"]
        block = str(int(family[-2:]) // 2) if split == "fresh" else row["pair_id"]
        groups[group] = (block, family)
        cell = row["field"], row["rule"], row["action"], row.get("reversed", False)
        _require(cell not in by_group[group], "Duplicate cell")
        by_group[group][cell] = uid
        key, answers = decide(group, row["prompt"], results)
        answers.update({m: preds[uid] for m, preds in direct.items()})
        for arm, ans in answers.items():
            hits[arm][uid] = ans == row["gold"]
        writer.write(json.dumps(dict(split=split, id=uid, key=key, gold=row["gold"],
                                     predictions={f"{m}_{s}": v for (m, s), v in answers.items()}))
                     + "\n")
    records = []
    for group, panel in by_group.items():
        block, family = groups[group]
        _require(panel.keys() == _CELLS, "Incomplete 16-cell panel")
        for (method, seed), run in hits.items():
            record = _score(run, panel)
            if method != "plain":
                _require(not record["order_flip"] and record["review_pass"] == int(
                    record["linked_move"] == record["fixed_move"] == 1), "Executor failed")
            records.append(dict(split=split, group=group, block=block, family=family,
                                method=method, seed=seed, **record))
    return records


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, key), **_mean(group)) for key, group in groups.items()]


def paired(rows, split, draws=10000):
    means = aggregate([r for r in rows if r["split"] == split], ("method", "block"))
    blocks = sorted({r["block"] for r in means})
    _require(len(blocks) == (12 if split == "fresh" else 64), "Unpaired blocks")
    lookup = {(r["method"], r["block"]): r["review_pass"] for r in means}
    diffs = [[lookup[m, b]-lookup[c, b] for b in blocks] for m, c in CONTRASTS]
    return [dict(split=split, method=m, baseline=c, difference=fmean(d),
                 ci95_low=lo, ci95_high=hi, blocks=len(blocks))
            for (m, c), d, (lo, hi) in zip(CONTRASTS, diffs, _bootstrap(diffs, draws), strict=True)]


def main():
    root = Path("artifacts/policy")
    old = root.parent / "robust"
    target = root / "report"
    target.mkdir(exist_ok=True)
    queries, scores = verify(root)
    frozen = _load(old / "report/frozen.json")["models"]
    challenge = root / "data/challenge.jsonl"
    _require(rt.digest(challenge) == HASH, "Fresh input changed")
    fresh = _read(challenge)
    data = hashlib.sha256(json.dumps(fresh, sort_keys=True).encode()).hexdigest(), [], fresh
    prior = _dataset(old / "data", "heldout")
    previous = [r for r in prior[2] if r["benchmark"] == "schedule"]
    dev = _dataset(old / "data", "development")[2]
    inventory = encode_cases(fresh) + encode_cases(previous) + encode_cases(dev)
    _require(queries == sorted(inventory, key=lambda r: r["key"]), "Unmatched inputs")
    validation = []
    for arm, (method, seed) in KEYS.items():
        correct = defaultdict(list)
        for r in dev:
            if r["field"] == "review" and r["action"] == "move":
                k, _ = decide(r["group"], r["prompt"], scores)
                correct[r["group"]].append((scores[k][arm] >= 0) == (r["rule"] == "linked"))
        _require(len(correct) == 32 and all(len(v) == 2 for v in correct.values()), "Bad dev")
        validation.append(dict(method=method, seed=seed, both_rules=fmean(map(all, correct.values()))))
    with (target / "answers.jsonl").open("w", encoding="utf8") as f:
        rows = panels("fresh", fresh, scores, directs(root / "results/direct_rules", data, frozen), f)
        rows += panels("previous", previous, scores, directs(old / "results/final", prior, frozen), f)
    _require(len(rows) == 17 * (96 + 384), "Missing predictions")
    summary = aggregate(rows, ("split", "method"))
    contrasts = paired(rows, "fresh") + paired(rows, "previous")
    for key, values in dict(summary=summary, cases=rows, validation=validation, contrasts=contrasts,
                            families=aggregate(rows, ("split", "method", "family")),
                            seeds=aggregate(rows, ("split", "method", "seed"))).items():
        _write_csv(target / f"{key}.csv", values[0].keys(), values)
    table = ["# Reading the scheduling rule", "",
             "A calendar passes when all four review decisions are right in both option orders. "
             "A rule reader makes just two independent classifications per calendar and wording. "
             "The executor performs arithmetic and enforces order invariance. "
             "Previous data are exploratory. All percentages average the fixed training seeds.", "",
             "| Test | Method | All eight | All twelve original | Move | Keep | Order flips |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        values = [f"{r[k]:.2%}" for k in ("review_pass", "full_pass", "linked_move",
                                         "fixed_move", "order_flip")]
        table.append(f"| {r['split']} | {r['method']} | " + " | ".join(values) + " |")
    table += ["", "## Fresh contrasts in percentage points", "",
              "Each 95% interval resamples 12 vocabulary blocks 10,000 times. "
              "Every block keeps eight schedules and all training seeds together.", ""]
    for r in contrasts[:len(CONTRASTS)]:
        table.append(f"- {r['method']} minus {r['baseline']}  {100*r['difference']:+.2f} "
                     f"[{100*r['ci95_low']:+.2f}, {100*r['ci95_high']:+.2f}]")
    gate = all(r["ci95_low"] > 0 for r in contrasts[1:4])
    table += ["", f"Teacher attribution criterion met — {gate}."]
    (target / "report.md").write_text("\n".join(table) + "\n", encoding="utf8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
