"""Development-only screen with common regularization and fixed random draws."""
import sys
import time
import csv
from pathlib import Path

import numpy as np
import torch

from student_space import arrays, draws, PILOT, BUDGETS, labels
from transfer import Transfer, Recipe

GRID = (.025, .1, .5, 2., 8.)
PRIOR = (0., .25, .5, 1., 1.5)
CANDIDATES = [
    ("gold", 0., 0., "mean", True),
    ("score", .1, 0., "mean", True), ("score", 1., 0., "mean", True),
    ("score", 10., 0., "mean", True),
    ("feature", 0., 1., "mean", True), ("feature", .1, 1., "mean", True),
    ("feature", .1, 10., "mean", True), ("feature", .1, 1., "delta", True),
    ("feature", .1, 1., "stack", True), ("feature", .1, 1., "final", True),
    ("feature", 0., 1., "mean", False), ("feature", 0., 1., "delta", False),
    ("feature", 0., 1., "stack", False), ("feature", 0., 10., "stack", False),
    ("feature", .1, 1., "stack", False), ("feature", 0., 1., "final", False),
    ("feature", 0., 1., "both", False),
]


def main(role, depth, delta):
    tag = f"{role}_{depth}_{delta}"
    path = Path(f"fit/pilot_{tag}.csv")
    start = time.monotonic()
    t = Transfer(arrays(dtype=torch.float32), depth, role, delta)
    d = draws(PILOT)
    print("Setup", tag, time.monotonic()-start, flush=True)
    val = labels("dev") > 0
    results = {}
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "scores", "hidden", "kind", "strip", "lam", "prior",
                         "avg", *[f"b{b}" for b in BUDGETS], "column"])
        for j, (arm, a, b, kind, strip) in enumerate(CANDIDATES):
            r = Recipe(arm, .5, 0., a, b, kind, strip)
            p = t.pilot(d, r, GRID, PRIOR)
            qualities = []
            for lam in GRID:
                for prior in PRIOR:
                    ma = arm if arm != "gold" or prior == 0. else "score"
                    pred = np.stack([p[budget, lam, prior] for budget in BUDGETS])
                    name = f"m{j}_l{lam}_p{prior}"
                    results[name] = pred
                    acc = ((pred > 0) == val).mean((1, 2)) * 100
                    writer.writerow([ma, a, b, kind, int(strip), lam, prior, np.mean(acc), *acc, name])
                    qualities.append((float(np.mean(acc)), lam, prior))
            f.flush()
            print(j, arm, a, b, kind, strip, max(qualities), round(time.monotonic() - start, 1), flush=True)
    # Keep all pilot margins, with lossless labels, in a separate development file.
    np.savez(f"fit/pilot_{tag}.npz", **results)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
