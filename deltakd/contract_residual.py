"""Exploratory residual distillation. Keep the original dev lock intact."""

import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from .contract_data import OUTPUT, load, read, save, sha
from .contract_grade import LOCK, frozen, graders, paired, scale, standardize, write_csv

NAMES = ("rank_labels", "rank_self", "rank_shuffle", "rank_teacher")
WEIGHTS = OUTPUT / "residual.safetensors"
FREEZE = OUTPUT / "residual.json"


def pairs(x):
    if not len(x) or len(x) % 2:
        raise ValueError("Expected complete pairs")
    return x[::2] - x[1::2]


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def residual(y, margins):
    """Remove the best linear prediction using the retriever gap, including the intercept."""
    design = np.column_stack((np.ones(len(y)), margins))
    return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]


def fit():
    student, teacher = [load_file(OUTPUT / f"train_{m}.safetensors") for m in ("student", "teacher")]
    rows = read(OUTPUT / "train.jsonl")
    if not all(a["linked"] and not b["linked"] and a["family"] == b["family"]
               for a, b in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("Broken training pair")
    lexical = pairs(np.array([r["margin"] for r in rows]))
    s = residual(pairs(student["margin"]), lexical)
    t = residual(pairs(teacher["margin"]), lexical)
    # Shuffle only within a clause type, preserving the type's empirical target distribution.
    types = np.array([r["family"] for r in rows[::2]])
    rng = np.random.default_rng(42)
    perm = np.arange(len(t))
    for name in sorted(set(types)):
        idx = rng.permutation(np.flatnonzero(types == name))
        perm[idx] = np.roll(idx, 1)
    y = np.column_stack((np.ones(len(s)), s, t[perm], t))
    x = pairs(normalize(student["hidden"].astype(float)))
    reg = np.square(x).sum() / x.shape[1]
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * reg, x.T @ y)
    save_file(dict(weights=w, permutation=perm, targets=y), WEIGHTS)


def vectors(split):
    x = load_file(OUTPUT / f"{split}_student.safetensors")["hidden"]
    return normalize(x.astype(float)) @ load_file(WEIGHTS)["weights"]


def hashes():
    return dict(lock=sha(LOCK), weights=sha(WEIGHTS), script=sha(Path(__file__)),
                **{split: sha(OUTPUT / f"{split}_student.safetensors") for split in ("train", "dev")})


def mix(lex, column, p):
    return (1-p["weight"])*standardize(lex, p["lex"]) + p["weight"]*standardize(column, p["head"])


def tune():
    if (OUTPUT / "test.jsonl").exists() or FREEZE.exists():
        raise ValueError("Already frozen")
    fit()
    scores, evaluate, micro = graders("dev")
    lex = scores["retrieval", 42]
    config, history = {}, []
    for m, col in zip(NAMES, vectors("dev").T, strict=True):
        options = []
        for weight in (0.1, 0.25, 0.5, 0.75):
            params = dict(weight=weight, lex=scale(lex), head=scale(col))
            vals = mix(lex, col, params)
            for k in range(-10, 31):
                result = micro(evaluate(vals >= k / 10))[2]
                options.append(dict(**params, threshold=k/10, dev_f1=result))
                history.append(dict(method=m, weight=weight, threshold=k/10, dev_f1=result))
        config[m] = max(options, key=lambda p: p["dev_f1"])
        print(m, config[m]["dev_f1"], config[m]["weight"], config[m]["threshold"])
    save(OUTPUT / "residual_grid.jsonl", history)
    with FREEZE.open("x") as f:
        json.dump(dict(config=config, files=hashes()), f, indent=2, allow_nan=False)
    print("Residual development lock", sha(FREEZE))


def test():
    meta = json.loads(FREEZE.read_bytes())
    if meta["files"] != hashes():
        raise ValueError("Exploratory method changed")
    scores, evaluate, micro = graders("test")
    lex = scores["retrieval", 42]
    raw, outcomes, details = {}, [], []
    for m, col in zip(NAMES, vectors("test").T, strict=True):
        cfg = meta["config"][m]
        vals = mix(lex, col, cfg)
        run = evaluate(vals >= cfg["threshold"])
        raw[m] = [run]
        p, r, f = micro(run)
        details.extend(dict(method=m, **row) for row in run)
        outcomes.append(dict(method=m, dev_f1=cfg["dev_f1"], precision=p, recall=r, f1=f))
    # Use exactly the same bootstrap implementation as the earlier comparison.
    for m in ("student", "teacher", "retrieval"):
        raw[m] = [[row for row in read(OUTPUT / "judgments.jsonl") if row["method"] == m]]
    alias = dict(matched="rank_teacher", labels="rank_labels", self="rank_self",
                 mismatch="rank_shuffle", student="student", teacher="teacher", retrieval="retrieval")
    stats = paired({k: raw[v] for k, v in alias.items()}, [r["contract"] for r in load("test")])
    for row in stats:
        a, b = alias[row["method"]], alias[row["baseline"]]
        row.update(method=a, baseline=b, difference=micro(raw[a][0])[2] - micro(raw[b][0])[2])
    save(OUTPUT / "residual_judgments.jsonl", details)
    save(OUTPUT / "residual_margins.jsonl", [dict(zip(NAMES, row)) for row in vectors("test")])
    write_csv("residual_results.csv", outcomes)
    write_csv("residual_contrasts.csv", stats)


if __name__ == "__main__":
    if json.loads(LOCK.read_bytes())["files"] != frozen():
        raise ValueError("Original pipeline changed")
    {"dev": tune, "test": test}[sys.argv[1]]()
