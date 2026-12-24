"""Choose cutoffs on public development contracts and grade frozen clause extractors."""

import csv
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean

import numpy as np

from deltakd.contract_data import OUTPUT, ROOT, load, read, save, sha
from scripts import readout

ARMS = {"retrieval": (42,), "student": (42,), "teacher": (42,),
        **dict.fromkeys(readout.METHODS, readout.SEEDS)}
LOCK = OUTPUT / "lock.json"


def group_items(candidates, items):
    lookup = {r["id"]: r for r in items}
    groups = {i: [] for i in lookup}
    if len(lookup) != len(items):
        raise ValueError("Duplicate item")
    for n, c in enumerate(candidates):
        r = lookup[c["item"]]
        if r["text"][c["start"]:c["end"]] != c["text"] or r["type"] != c["family"]:
            raise ValueError("Changed candidate text or type")
        groups[c["item"]].append(n)
    return groups, lookup


def reply(candidates, chosen):
    ordered = sorted((candidates[i] for i in chosen), key=lambda r: r["start"])
    return "\n".join("<clause>" + r["text"] + "</clause>" for r in ordered) or "NONE"


def graders(split):
    sys.path.insert(0, str(ROOT / "source/workspace"))
    from clauses import score

    data = read(OUTPUT / f"{split}.jsonl")
    items = load(split)
    groups, lookup = group_items(data, items)
    scores = json.loads((OUTPUT / f"{split}_scores.json").read_bytes())
    vectors = {}
    for m, seeds in ARMS.items():
        for s in seeds:
            values = ([c["margin"] for c in data] if m == "retrieval" else
                      scores[m if m in ("student", "teacher") else f"{m}_{s}"])
            arr = np.array(values, dtype=float)
            if arr.shape != (len(data),) or not np.isfinite(arr).all():
                raise ValueError("Missing or invalid candidate margins")
            vectors[m, s] = arr

    @lru_cache(maxsize=None)
    def grade(i, chosen):
        r = lookup[i]
        text = reply(data, chosen)
        counts = score.counts(r["text"], [tuple(x) for x in r["spans"]], text)
        return dict(item=i, reply=text, clause=r["type"], **counts)

    def evaluate(mask):
        return [grade(i, tuple(k for k in ids if mask[k])) for i, ids in groups.items()]

    return vectors, evaluate, score.micro


def scale(x):
    return [float(x.mean()), max(float(x.std()), 1e-8)]


def standardize(x, params):
    return (x - params[0]) / params[1]


def frozen():
    paths = [OUTPUT / k for k in ("heads.safetensors", "retrieval.joblib", "train.jsonl",
                                   "dev.jsonl", "dev_scores.json", "fit.json")]
    paths += [Path(__file__), Path(readout.__file__), Path("scripts/contract_features.py"),
              Path("deltakd/contract_data.py"), ROOT / "source/workspace/clauses/score.py",
              ROOT / "source/data/types.json"]
    return {p.name: sha(p) for p in paths}


def apply(vectors, params, m):
    left = standardize(vectors["retrieval", 42], params["lexical"])
    return [(1-params["weight"])*left + params["weight"]*standardize(
        vectors[m, s], params["scales"][str(s)]) for s in ARMS[m]]


def tune():
    if LOCK.exists() or (OUTPUT / "test.jsonl").exists():
        raise ValueError("Refusing to tune after freezing a configuration")
    vectors, evaluate, micro = graders("dev")
    winners, history = {}, []
    for m, seeds in ARMS.items():
        choice = None
        grid = (0.,) if m == "retrieval" else (0.25, 0.5, 0.75, 1.)
        for weight in grid:
            config = dict(lexical=scale(vectors["retrieval", 42]), weight=weight,
                          scales={str(s): scale(vectors[m, s]) for s in seeds})
            values = apply(vectors, config, m)
            for k in range(-10, 31):
                threshold = k / 10
                scores = [micro(evaluate(x >= threshold))[2] for x in values]
                row = dict(method=m, weight=weight, cutoff=threshold, f1=fmean(scores), scores=scores)
                history.append(row)
                if choice is None or row["f1"] > choice["dev_f1"]:
                    choice = dict(**config, cutoff=threshold, dev_f1=row["f1"])
        winners[m] = choice
        print(m, choice["weight"], choice["cutoff"], round(choice["dev_f1"], 5))
    save(OUTPUT / "grid.jsonl", history)
    readout.write(LOCK, dict(config=winners, files=frozen()))
    print("Frozen", sha(LOCK))


def f1(counts):
    # Shape (..., seeds, components). Score each seed before averaging.
    pw, cw, n, found = np.moveaxis(counts, -1, 0)
    return np.mean(2*cw*found / np.maximum(1, cw*n + pw*found), axis=-1)


def paired(raw, ids, n=10000):
    contracts = sorted(set(ids))
    matrix = np.array([[int(c == k) for c in ids] for k in contracts], dtype=np.int64)
    rng = np.random.default_rng(42)
    sample = rng.multinomial(len(contracts), np.full(len(contracts), 1/len(contracts)), size=n)
    simulations = {}
    for m, runs in raw.items():
        x = np.array([[[v[k] for k in ("pred_words", "correct_words", "labels", "found")]
                       for v in run] for run in runs])
        grouped = np.einsum("ci,sij->csj", matrix, x)
        out = sample.astype(float) @ grouped.reshape(len(contracts), -1)
        simulations[m] = f1(out.reshape(n, len(runs), 4))
    contrasts = []
    for a, b in [("matched", k) for k in ("labels", "mismatch", "self", "retrieval")] + [
            ("labels", "retrieval"), ("student", "retrieval"), ("teacher", "retrieval")]:
        diff = simulations[a] - simulations[b]
        low, high = np.quantile(diff, [0.025, 0.975])
        contrasts.append(dict(method=a, baseline=b, low=low, high=high, contracts=len(contracts)))
    return contrasts


def write_csv(name, rows):
    with (OUTPUT / name).open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def grade():
    locked = json.loads(LOCK.read_bytes())
    if locked["files"] != frozen():
        raise ValueError("Changed files after development lock")
    vectors, evaluate, micro = graders("test")
    rows = load("test")
    raw, details, seeds, types, summary = {}, [], [], [], []
    for method, cfg in locked["config"].items():
        raw[method] = []
        for seed, vector in zip(ARMS[method], apply(vectors, cfg, method), strict=True):
            run = evaluate(vector >= cfg["cutoff"])
            if [r["item"] for r in run] != [r["id"] for r in rows]:
                raise ValueError("Unexpected evaluation order")
            raw[method].append(run)
            details.extend(dict(method=method, seed=seed, **r) for r in run)
            p, r, f = micro(run)
            seeds.append(dict(method=method, seed=seed, precision=p, recall=r, f1=f))
            by_type = defaultdict(list)
            for rec in run:
                by_type[rec["clause"]].append(rec)
            for t, group in by_type.items():
                types.append(dict(method=method, seed=seed, clause=t, items=len(group), f1=micro(group)[2]))
        means = {k: fmean(x[k] for x in seeds if x["method"] == method)
                 for k in ("precision", "recall", "f1")}
        summary.append(dict(method=method, dev_f1=cfg["dev_f1"], **means))
        print(method, means)
    intervals = paired(raw, [r["contract"] for r in rows])
    means = {r["method"]: r["f1"] for r in summary}
    for row in intervals:
        row["difference"] = means[row["method"]]-means[row["baseline"]]
    save(OUTPUT / "judgments.jsonl", details)
    for name, results in [("results", summary), ("contrasts", intervals), ("seeds", seeds),
                          ("clause_types", types)]:
        write_csv(name+".csv", results)


if __name__ == "__main__":
    {"dev": tune, "test": grade}[sys.argv[1]]()
