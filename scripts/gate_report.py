"""Verify candidate selection, timing order, checksums, rounding effects and quality."""

import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from deltakd.contract_data import OUTPUT, read, save, sha
from deltakd.contract_grade import graders
from deltakd.contract_residual import FREEZE, NAMES, WEIGHTS, mix, vectors
from scripts import contract_gate as gate


def report():
    dest = gate.DEST
    meta = json.loads((dest / "timings.json").read_bytes())
    if (meta["script"] != sha(Path(gate.__file__)) or meta["head"] != sha(WEIGHTS)
            or meta["mode_lock"] != sha(FREEZE) or meta["limit"] != gate.LIMIT):
        raise ValueError("Gate parameters changed")
    passes = meta["passes"]
    if [r["mode"] for r in passes] != ["full", "gated", "gated", "full"]:
        raise ValueError("Incomplete timings")
    refs, evaluate, micro = graders("test")
    lex = refs["retrieval", 42]
    ids = np.asarray(meta["selected"])
    signal = vectors("test")
    lookup = json.loads(FREEZE.read_bytes())["config"]
    random = np.random.default_rng(42).choice(len(lex), len(ids), replace=False)
    raw, totals, masks = {}, [], {}
    recorded = read(OUTPUT / "residual_judgments.jsonl")
    for name in gate.TARGETS:
        j = NAMES.index(name)
        cfg = lookup[name]
        if not np.array_equal(np.flatnonzero(gate.active(lex, cfg)), ids):
            raise ValueError("Unexpected gate")
        center = np.full(len(lex), cfg["head"][0])
        original = mix(lex, signal[:, j], cfg) >= cfg["threshold"]
        clipped = gate.decide(lex, signal[:, j], cfg)
        sparse = center.copy()
        sparse[ids] = signal[ids, j]
        if not np.array_equal(clipped, gate.decide(lex, sparse, cfg)):
            raise ValueError("Gate changed a clipped prediction")
        compare = center.copy()
        compare[random] = signal[random, j]
        modes = dict(original=original, clipped=clipped, no_correction=gate.decide(lex, center, cfg),
                     random=gate.decide(lex, compare, cfg))
        for i, record in enumerate(passes):
            if sha(dest / record["file"]) != record["sha256"]:
                raise ValueError("Different timing predictions")
            arr = np.load(dest / record["file"], allow_pickle=False)
            if arr.shape != (record["candidates"], len(NAMES)) or not np.isfinite(arr).all():
                raise ValueError("Bad prediction matrix")
            values = center.copy()
            if record["mode"] == "full":
                values[:] = arr[:, j]
            else:
                values[ids] = arr[:, j]
            modes[f"{record['mode']}_{i}"] = gate.decide(lex, values, cfg)
        for mode, mask in modes.items():
            run = evaluate(mask)
            if mode == "original" and run != [{k: v for k, v in r.items() if k != "method"}
                                               for r in recorded if r["method"] == name]:
                raise ValueError("Initial scores did not reproduce")
            p, r, f1 = micro(run)
            key = f"{name}_{mode}"
            raw[key] = run
            masks[key] = mask
            totals.append(dict(head=name, mode=mode, precision=p, recall=r, f1=f1,
                               changes_vs_original=int((mask != original).sum()),
                               changes_vs_full=int((mask != modes["full_0"]).sum())))
    np.savez_compressed(dest / "masks.npz", random_indices=random, **masks)
    save(dest / "outcomes.jsonl", (dict(name=k, **row) for k, group in raw.items() for row in group))
    with (dest / "scores.csv").open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=totals[0])
        w.writeheader()
        w.writerows(totals)
    full, partial = [fmean(p["elapsed_s"] for p in passes if p["mode"] == k) for k in ("full", "gated")]
    full_tokens, used_tokens = [p["tokens"] for p in passes[:2]]
    summary = dict(full_s=full, gated_s=partial, speedup=full/partial, time_saved=1-partial/full,
                   candidate_saving=1-len(ids)/len(lex), token_saving=1-used_tokens/full_tokens,
                   full=len(lex), selected=len(ids), items=len(raw["rank_teacher_original"]))
    with (dest / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    report()
