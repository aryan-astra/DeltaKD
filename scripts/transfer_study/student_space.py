"""Common train-only transformations and deterministic samples for the linear students."""
from pathlib import Path
import json
import numpy as np
import torch

MAIN = ("qqp", "paws", "redis")
DEPTHS = (14, 20, 25, 28)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BUDGETS = (16, 64, 256)
PILOT = tuple(range(1861, 1869))
REPEATS = tuple(range(61002, 61034))
torch.set_num_threads(2)


def rows(part):
    return json.loads(Path(f"run/{part}.json").read_text())


def labels(part):
    return np.array([2 * r["y"] - 1 for r in rows(part)], dtype="d")


def groups(part):
    return np.array([MAIN.index(r["domain"]) for r in rows(part)])


def tensor(v, dtype=torch.float64):
    return torch.as_tensor(v, device=DEVICE, dtype=dtype)


def index(ix):
    return tensor(ix, torch.long)


def solve(mat, rhs, lam=0.):
    mat = (mat + mat.mT) * .5
    mat.diagonal(dim1=-2, dim2=-1).add_(lam)
    return torch.cholesky_solve(rhs, torch.linalg.cholesky(mat))


def draws(seeds, budgets=BUDGETS):
    """Six balanced cells, nested labels, separate pilot and final seed ranges."""
    g, y = groups("train"), labels("train")
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = [rng.permutation(np.flatnonzero((g == a) & (y == b)))
                for a in range(3) for b in (-1, 1)]
        assert all(len(p) == 768 for p in perm)
        out.append(np.stack(perm, axis=-1).ravel())
    return {b: index(np.stack(out)[:, :3*b]) for b in budgets}


def cache(part, base="run"):
    with np.load(f"{base}/{part}_student.npz") as z:
        return z["states"]


class Scale:
    """Use the same train centroids for both text orders. Index 3 is the pooled fallback."""
    def __init__(self, x, partner=None, mode="group", depth=28):
        assert mode in ("group", "pool")
        self.size = DEPTHS.index(depth) + 1
        self.mode = mode
        groups_train = groups("train")
        center, scales = [], []
        fit = x if partner is None else torch.cat((x, partner), dim=0)
        ix = np.tile(groups_train, 1 if partner is None else 2)
        for k in range(4):
            sub = fit[index(np.flatnonzero(ix == k))] if k < 3 else fit
            mu = sub.mean(dim=0)
            center.append(mu)
            norm = ((sub - mu).square().sum(-1).mean(dim=0) * self.size).sqrt()
            scales.append(norm)
        self.center, self.scale = torch.stack(center), torch.stack(scales)[:, :, None]

    def encode(self, states, domains):
        n, d = len(states), self.size
        select = index(domains) if self.mode == "group" else index(np.full(n, 3))
        return ((states[:, :d] - self.center[select, :d]) / self.scale[select, :d]).reshape(n, -1)

    def fold(self, weight):
        """Map shared standardized weights to raw vector(s) and per-domain intercepts."""
        w = weight.reshape(self.size, 1024, -1)
        sel = list(range(4)) if self.mode == "group" else [3]*4
        coef = w[None] / self.scale[sel, :self.size, :, None]
        offset = -(coef * self.center[sel, :self.size, :, None]).sum((1, 2))
        return coef.flatten(1, 2), offset


def arrays(base="run", dtype=torch.float64):
    return [tensor(cache(k, base), dtype) for k in ("train", "reverse", "dev")]


def design(data, mode="group", depth=28, order="both"):
    x, swap, dev = data
    transform = Scale(x, None if order == "original" else swap, mode, depth)
    g = groups("train")
    a = transform.encode(x, g)
    b = transform.encode(swap, g)
    v = transform.encode(dev, groups("dev"))
    if order == "original":
        return a, torch.zeros_like(a), v, transform
    assert order in ("mean", "both", "strong")
    m, dif = (a + b) / 2, (a - b) / 2
    return m, dif * {"mean": 0., "both": 1., "strong": 2.}[order], v, transform


def export_np(array):
    return array.detach().cpu().numpy()


def full_ridge(m, dif, targets, lam):
    return solve(m.T @ m + dif.T @ dif, m.T @ targets, lam)


def report(scores, truth):
    return export_np(((scores > 0) == (truth[:, None] > 0)).double().mean(0)) * 100
