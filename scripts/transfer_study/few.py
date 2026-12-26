"""Fit all locked scarce-label comparisons without opening any panel data."""
from dataclasses import asdict
import time
from pathlib import Path
import json

import numpy as np
import torch

from student_space import (BUDGETS, REPEATS, arrays, design, draws, export_np, groups,
                           tensor, labels)
from score_basis import score_matrix
from gold_search import gold
from transfer import Recipe, Transfer
from views import aligned
from restore_study import fingerprint

FOLDER = Path("fit/low")
FIXED = [
    Recipe("aligned", 2., .25, 0., 10., "stack", False),
    Recipe("score", .5, 1.5, 10.),
    Recipe("score_matched", 2., .25, 10.),
    Recipe("gold_matched", .5),
    Recipe("prior", 2., .25),
    Recipe("hidden_only", 2., 0., 0., 10., "stack", False),
    Recipe("reverse", 2., .25, 0., 10., "reverse", False),
    Recipe("partial", 2., .25, 0., 10., "stack", True),
    *[Recipe(f"null{i}", 2., .25, 0., 10., "stack", False, n)
      for i, n in enumerate((3301, 7601, 12101))],
]
# These may be computed more than once across teachers. Keep the main controls separate.
GOLD = {
    "gold": ("pool", 20, "original", .1),
    "gold20": ("pool", 20, "strong", .025),
    "gold28": ("group", 28, "strong", .1),
    "gold28orig": ("group", 28, "original", .1),
}


def write(name, scale, weights, dev, config):
    w = torch.cat(weights, dim=1)
    assert w.shape == (1024*scale.size, len(BUDGETS)*len(REPEATS))
    assert torch.isfinite(w).all()
    path = FOLDER / (name+".npz")
    np.savez(path, w=export_np(w), center=export_np(scale.center[:, :scale.size]),
             scale=export_np(scale.scale[:, :scale.size]), mode=scale.mode,
             dev=export_np(dev @ w), config=json.dumps(config, sort_keys=True))
    print(name, fingerprint(path), flush=True)


def fit(data, samples, role, alias, conditions):
    t = Transfer(data, 20, role, .05, "both")
    t.bs = aligned(t.m, t.j, score_matrix(role, "balanced"))
    for recipe in conditions:
        xa = t.covariance(recipe)
        weights = []
        for ids in samples.values():
            w = [t.fit(recipe, ix, xa) for ix in ids.split(4)]
            weights.append(torch.cat(w, dim=1))
        config = {**asdict(recipe), "role": role, "delta": .05, "depth": 20,
                  "basis": "balanced", "unlabeled": 4608}
        write(alias+recipe.method, t.scale, weights, t.dev, config)
    return t


def train():
    FOLDER.mkdir(exist_ok=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    x = arrays()
    y = tensor(labels("train"))
    samples = draws(REPEATS)
    np.savez("fit/draws.npz", seeds=REPEATS, **{str(k): export_np(ids) for k, ids in samples.items()})
    for name, (mode, depth, order, lam) in GOLD.items():
        m, d, v, s = design(x, mode, depth, order)
        weights = [torch.cat([gold(m, d, y, part, lam, order) for part in ids.split(2)], dim=1)
                   for ids in samples.values()]
        write(name, s, weights, v, dict(depth=depth, order=order, lam=lam, role="none"))
        del m, d, v, s, weights
    fit(x, samples, "teacher", "", FIXED)
    # The reversed student can use its own two-order logits and deeper states with no big model.
    fit(x, samples, "self", "self_", [
        Recipe("only", 2., .25, 0., 10., "reverse", False), Recipe("score", .5, 1.5, 10.)])
    # Fixed transfer of the main design to a second, larger teacher.
    fit(x, samples, "large", "large_", [
        recipe for recipe in FIXED if recipe.method in
        ("aligned", "score", "score_matched", "hidden_only", "null0", "null1", "null2")])
    audit = dict(seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 budgets=BUDGETS, seeds=REPEATS, models={p.name: fingerprint(p) for p in sorted(FOLDER.glob("*.npz"))})
    assert len(audit["models"]) == len(FIXED) + len(GOLD) + 2 + 7
    print("Validated", len(audit["models"]), "systems", audit["seconds"], "seconds", flush=True)
    Path("fit/low.json").write_text(json.dumps(audit, sort_keys=True, indent=2))


if __name__ == "__main__":
    train()
