"""Challenge hidden-state transfer with richer, equal-call teacher score models."""
import csv
import sys
from pathlib import Path
import torch
import numpy as np

from pilot import GRID, PRIOR
from student_space import PILOT, BUDGETS, arrays, draws, groups, labels, tensor, index
from transfer import Transfer, Recipe
from views import signals, margins, standardize, partitions, aligned


def score_views(role):
    p, s = signals(role)
    raw = margins(role)
    delta = standardize(raw[:, 0] - raw[:, 1])[:, None]
    ab = s[:, :2]
    total = standardize(raw[:, 0] + raw[:, 1])[:, None]
    yield "three", s
    yield "contrast", delta
    yield "positive", ab[:, :1]
    yield "negative", ab[:, 1:]
    yield "two", ab
    yield "soft", s[:, 2:]
    z = torch.column_stack([delta, total])
    yield "balanced", z
    yield "quadratic", standardize(torch.cat([z, z.square(), z.prod(1, keepdim=True)], dim=1))
    yield "curves", standardize(torch.cat([ab, torch.tanh(ab), torch.tanh(2*ab), delta, p[:, None]], dim=1))
    domains = index(groups("train"))
    yield "source", s[:, :, None].mul(torch.nn.functional.one_hot(domains, 3)[:, None, :]).flatten(1)


def score_matrix(role, name):
    return next(s for k, s in score_views(role) if k == name)


def main(role, depth, delta):
    t = Transfer(arrays(dtype=torch.float32), depth, role, delta)
    val = labels("dev") > 0
    d = draws(PILOT)
    dest = Path(f"fit/rich_{role}_{depth}_{delta}")
    out = {}
    with open(str(dest)+".csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["basis", "scores", "lam", "prior", "avg", "b16", "b64", "b256", "key"])
        for name, matrix in score_views(role):
            t.bs = aligned(t.m, t.j, matrix)
            best = []
            for a in (.1, 1., 10.):
                preds = t.pilot(d, Recipe("score", .5, scores=a), GRID, PRIOR)
                for lam in GRID:
                    for prior in PRIOR:
                        k = f"{name}_{a}_{lam}_{prior}"
                        v = np.stack([preds[b, lam, prior] for b in BUDGETS])
                        out[k] = v
                        r = ((v > 0) == val).mean((1, 2))*100
                        writer.writerow([name, a, lam, prior, r.mean(), *r, k])
                        best.append((float(r.mean()), k))
            f.flush()
            print(role, depth, delta, max(best), flush=True)
    np.savez(str(dest) + ".npz", **out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
