"""A strong gold comparator with access to both sentence orders at every label budget."""
import csv
from pathlib import Path
import numpy as np
import torch

from student_space import (PILOT, BUDGETS, arrays, draws, design, groups, labels,
                           tensor, export_np, solve)

LAMBDAS = (.025, .1, .5, 2., 8.)


def gold(m, d, y, ids, lam, order):
    # The label view and order-difference view use the same labeled rows only.
    a = m[ids]
    target = y[ids, None]
    if order in ("both", "strong"):
        a = torch.cat([a, d[ids]], dim=1)
        target = torch.cat([target, torch.zeros_like(target)], dim=1)
    w = a.mT @ solve(a @ a.mT, target, lam)
    return w[:, :, 0].T


def main():
    data = arrays(dtype=torch.float32)
    dev = labels("dev")
    y = tensor(labels("train"), torch.float32)
    d = draws(PILOT)
    scores = {}
    with Path("fit/gold_search.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "depth", "order", "lam", "avg", "b16", "b64", "b256", "name"])
        for depth in (20, 28):
            for mode in ("group", "pool"):
                for order in ("original", "mean", "both", "strong"):
                    m, diff, v, _ = design(data, mode, depth, order)
                    for lam in LAMBDAS:
                        name = f"{mode}_{depth}_{order}_{lam}"
                        logits = []
                        for b in BUDGETS:
                            w = gold(m, diff, y, d[b], lam, order)
                            logits.append(export_np(v @ w).T)
                        scores[name] = np.stack(logits)
                        a = ((scores[name] > 0) == (dev > 0)).mean((1, 2)) * 100
                        writer.writerow([mode, depth, order, lam, np.mean(a), *a, name])
                    f.flush()
                    print("Checked", depth, mode, order, flush=True)
    np.savez("fit/gold_search.npz", **scores)


if __name__ == "__main__":
    main()
