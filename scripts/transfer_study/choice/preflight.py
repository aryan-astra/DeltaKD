"""Semantic and numerical checks on synthetic train examples. No evaluation answer access."""
import numpy as np
import torch
from choice.fit import samples
from choice.view import shift, target_view, null, unit
from choice.evaluate import contrasts
from choice.data import DATASETS, COUNT
from student_space import tensor, BUDGETS, REPEATS, index, solve
from views import aligned, hypothesis


def main():
    torch.manual_seed(4001)
    rng = np.random.default_rng(7)
    for dataset, (_, _, k) in DATASETS.items():
        a = torch.arange(k)[None].repeat(2, 1)
        assert torch.equal(shift(torch.roll(a, -1, dims=1)), a)
        perms, order = samples(k)
        for b in BUDGETS:
            for i, idx in enumerate(perms[b]):
                assert torch.equal((idx // k).unique(), index(np.sort(order[i, :b])))
                assert torch.equal(idx % k, index(np.tile(np.arange(k), b)))
        scores = tensor(rng.normal(size=(COUNT, 2, k)))
        lengths = tensor(rng.integers(60, 160, (COUNT, 1)))
        data = dict(logits=scores, lengths=lengths.expand(-1, 2))
        p, basis, frame, sort = target_view(data)
        assert p.reshape(COUNT, k).sum(1).abs().max() < 1e-7
        assert frame.shape[1]==2+3*(k-1)
        h = tensor(rng.normal(size=(COUNT, k, 10)))
        h = unit((h-h.mean(1, keepdim=True)).flatten(0, 1))
        n = null(h, frame, sort, 12101)
        assert n.reshape(COUNT, k, -1).sum(1).abs().max() < 1e-7
        assert (h-n).norm() > .5*h.norm()
        m = tensor(rng.normal(size=(len(p), 16)))
        d = tensor(rng.normal(size=m.shape))
        j = hypothesis(m, d, .05)
        bh = aligned(m, j, h)
        eye = torch.eye(m.shape[1], device=m.device, dtype=m.dtype)
        cov = (eye+10*bh@bh.T)/11
        x = m+d
        xa = (x+10*(x@bh)@bh.T)/11
        assert torch.allclose(x@cov, xa)
        goal = tensor(rng.normal(size=(len(p), 1)))
        idx = perms[16][0]
        prior = .25*j@p[:, None]
        ell = x[idx]
        a = prior + xa[idx].T @ solve(ell@xa[idx].T, goal[idx]-ell@prior, 2.)
        reg = 2*torch.linalg.inv(cov)
        b = torch.linalg.solve(ell.T@ell+reg, ell.T@goal[idx]+reg@prior)
        assert (a-b).abs().max() < 1e-10
        print(dataset, "rotation, nested labels, target, shuffle, primal-dual equivalence OK")


if __name__ == "__main__":
    main()
