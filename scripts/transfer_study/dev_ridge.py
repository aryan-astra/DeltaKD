"""Gold-only development survey. Never reads the study exam or any test keys."""
import csv
from pathlib import Path
import time

import numpy as np
import torch

from student_space import (DEPTHS, MAIN, arrays, design, export_np, full_ridge, groups,
                           index, labels, report, solve, tensor)

LAMBDAS = (.025, .10, .5, 2., 8.)


def main():
    t0 = time.monotonic()
    data = arrays()
    y = tensor(labels("train"))[:, None]
    t = tensor(labels("dev"))
    scores, weights = {}, {}
    g = groups("dev")
    with open("fit/supervised.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "depth", "order", "lam", "acc", *MAIN, "name"])
        for mode in ("group", "pool"):
            for depth in DEPTHS[::-1]:
                for order in ("original", "both", "mean", "strong"):
                    m, d, z, scale = design(data, mode, depth, order)
                    lhs, rhs = m.T @ m + d.T @ d, m.T @ y
                    row = []
                    for lam in LAMBDAS:
                        w = solve(lhs, rhs, lam)
                        if (mode, depth, order, lam) == ("group", 28, "original", .5):
                            prior = np.load("run/frozen_heads.npy")[:, :1]
                            change = float(abs(export_np(w) - prior).max())
                            assert change < 1e-8
                            print("Archived supervised coefficient parity", change, flush=True)
                        s = z @ w
                        name = f"{mode}_{depth}_{order}_{lam}"
                        scores[name] = export_np(s).ravel()
                        weights[name] = export_np(w).ravel()
                        a = report(s, t)[0]
                        by = []
                        for k in range(3):
                            ix = index(np.flatnonzero(g == k))
                            by.append(report(s[ix], t[ix])[0])
                        row.append(round(a, 2))
                        writer.writerow([mode, depth, order, lam, a, *by, name])
                    f.flush()
                    print(mode, depth, order, row, "elapsed", round(time.monotonic()-t0, 2), flush=True)
    np.savez("fit/supervised_dev.npz", **scores)
    np.savez("fit/supervised_w.npz", **weights)


if __name__ == "__main__":
    main()
