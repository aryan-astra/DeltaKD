"""Knowledge transfer into a single early-exit vector via a teacher-shaped ridge penalty."""
from dataclasses import dataclass
import numpy as np
import torch

from student_space import (design, labels, index, tensor, export_np, solve, groups, draws)
from views import signals, aligned, vectors, hypothesis


@dataclass(frozen=True)
class Recipe:
    method: str
    lam: float
    prior: float = 0.
    scores: float = 0.
    hidden: float = 0.
    kind: str = "mean"
    residual: bool = True
    shuffle: int | None = None


class Transfer:
    """One alignment map shared across sizes and replicates.

    J sends each unlabeled target matrix to frozen student coefficients. The
    correction uses covariance A = I + a Bs Bs' + b Bh Bh'. At deployment
    there is no teacher, stored example, or auxiliary head.
    """
    def __init__(self, data, depth=20, role="teacher", delta=.5, order="both"):
        dtype = data[0].dtype
        m, d, self.dev, self.scale = design(data, "group", depth, order)
        # The label correction uses the one deployed orientation.
        self.x = self.scale.encode(data[0], groups("train"))
        self.m, self.role, self.dtype = m, role, dtype
        self.j = hypothesis(m, d, delta)
        p, s = signals(role)
        self.base = (self.j @ p.to(dtype))[:, None]
        self.bs = aligned(m, self.j, s)
        self.y = tensor(labels("train"), dtype)
        self.n = len(m)
        self.aux = None
        self.bh = None

    def feature(self, kind, residual, shuffle):
        key = (kind, residual, shuffle)
        if key != self.aux:
            self.bh = None
            self.bh = aligned(self.m, self.j, vectors(self.role, kind, residual, shuffle))
            self.aux = key
        return self.bh

    def covariance(self, recipe):
        """Return X A. Scaling all terms only changes the ridge strength."""
        x = self.x
        if recipe.scores:
            x = x + recipe.scores * (self.x @ self.bs) @ self.bs.T
        if recipe.hidden:
            h = self.feature(recipe.kind, recipe.residual, recipe.shuffle)
            x = x + recipe.hidden * (self.x @ h) @ h.T
        return x / (1 + recipe.scores + recipe.hidden)

    def fit(self, recipe, ix, xa=None):
        if xa is None:
            xa = self.covariance(recipe)
        # All draws have the same budget. The only accessed gold values are y[ix].
        p = self.base * recipe.prior
        err = self.y[ix, None] - self.x[ix] @ p
        alpha = solve(self.x[ix] @ xa[ix].mT, err, recipe.lam)
        w = p + xa[ix].mT @ alpha
        return w.squeeze(-1).T

    def pilot(self, draws, recipe, strengths, priors):
        """Solve multiple prior strengths with the same factorization."""
        xa = self.covariance(recipe)
        dev = self.dev
        results = {}
        pre = tensor(priors, self.dtype)[None, :]
        base = self.base @ pre
        for budget, ix in draws.items():
            x, a = self.x[ix], xa[ix]
            gram = x @ a.mT
            err = self.y[ix, None] - x @ base
            for lam in strengths:
                alpha = solve(gram, err, lam)
                w = base + a.mT @ alpha
                pred = dev @ w
                assert torch.isfinite(pred).all()
                for j, prior in enumerate(priors):
                    results[budget, lam, prior] = export_np(pred[:, :, j])
        return results


def check(transfer, r, ix):
    """Independent direct solve on a thin synthetic subproblem and full fold check."""
    x = transfer.x
    xa = transfer.covariance(r)
    # Exact covariance symmetry and orientation of the dual update.
    ids = ix[0, :24]
    s = x[ids] @ xa[ids].T
    assert (s-s.T).abs().max() < 1e-9
    w = transfer.fit(r, ix[:1], xa)
    # w - p + (A X_L' / lambda) (X_L w - y_L) = 0.
    ids = ix[0]
    error = x[ids] @ w - transfer.y[ids, None]
    grad = (w-transfer.base*r.prior)*r.lam + xa[ids].T @ error
    assert grad.abs().max() < 1e-8
    coef, bias = transfer.scale.fold(w)
    val = transfer.dev @ w
    return float(grad.abs().max()), export_np(val), export_np(coef), export_np(bias)
