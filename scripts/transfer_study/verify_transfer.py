"""Numerical invariants for privileged feature transfer (run before fitting for confirmation)."""
from pathlib import Path
import json

import numpy as np
import torch

from student_space import (PILOT, REPEATS, BUDGETS, arrays, design, export_np, draws,
                           groups, labels, index, solve, tensor)
from transfer import Transfer, Recipe, check
from views import matched_null, partitions, standardize, vectors, nuisance, signals


def main():
    torch.manual_seed(632)
    x = torch.randn(320, 48, dtype=torch.float64, device="cuda")
    b = torch.randn(48, 12, dtype=torch.float64, device="cuda")
    u = torch.randn(320, 5, dtype=torch.float64, device="cuda")
    u, _ = torch.linalg.qr(u)
    h = x @ b
    null = matched_null(h, u, u[:, 4], 39198)
    gram_diff = float((null.T @ null - h.T @ h).abs().max())
    assert gram_diff < 1e-7 and (h - null).abs().mean() > .1
    assert (u.T @ (null-h)).abs().max() < 1e-8
    cov = torch.eye(48, device=x.device, dtype=x.dtype) + .05*b @ b.T
    lam = .4
    y = u[:, 3:4]
    w0 = torch.linalg.solve(x.T @ x + lam*torch.linalg.inv(cov), x.T @ y)
    w1 = cov @ x.T @ solve(x @ cov @ x.T, y, lam)
    diff = float((w0-w1).abs().max())
    assert diff < 1e-9
    assert not set(PILOT) & set(REPEATS)
    samples = draws(REPEATS)
    for count, ids in samples.items():
        assert torch.equal(ids, samples[max(BUDGETS)][:, :3*count])
        for row in export_np(ids):
            assert len(set(row)) == 3*count
            for g in range(3):
                a = labels("train")[row[groups("train")[row] == g]]
                assert len(a) == count and a.sum() == 0
    data = arrays()
    tr = Transfer(data, 20, "teacher")
    err = []
    for r in [Recipe("labels", .5), Recipe("scores", .1, .25, 10.),
              Recipe("features", 2., 0., 0., 1., "mean", False),
              Recipe("control", 2., 0., 0., 1., "mean", False, 3301)]:
        grad, val, w, b0 = check(tr, r, samples[16][:1])
        raw = export_np(data[-1])[:, :2].reshape(len(val), -1)
        real = np.stack([raw[j] @ w[g] + b0[g] for j, g in enumerate(groups("dev"))])
        error = float(np.max(abs(real - val)))
        assert error < 1e-8
        err.append(dict(name=r.method, normal_equation=grad, folded_max=error))
    s, p = signals("teacher")
    h, z = vectors("teacher", "mean", False), vectors("teacher", "mean", False, 3301)
    fixed = nuisance("teacher")
    assert ((h.T @ h) - z.T @ z).abs().max() < 1e-7
    for i in partitions():
        assert (fixed[i].T @ (h[i] - z[i])).abs().max() < 1e-7
    # Both-order ridge from [M; D] at unit order cost equals a
    # half-weight stack. Swapping the lexical order of any training pair
    # cannot change these sufficient statistics.
    a, d, _, _ = design(data, "group", 14, "both")
    left = a.T @ a + d.T @ d
    right = ((a+d).T @ (a+d) + (a-d).T @ (a-d))/2
    order = float((left-right).abs().max())
    assert order < 1e-8
    summary = dict(orientation_error=order, gram_error=gram_diff, primal_vs_dual=diff,
                   repeats=len(REPEATS), error=err)
    print(summary)
    Path("fit/identities.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
