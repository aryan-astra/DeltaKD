"""Teacher-only training views. No target labels enter scaling, alignment or nulls."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from student_space import groups, tensor, index, cache, solve, export_np


@lru_cache(maxsize=None)
def partitions():
    return tuple(index(np.flatnonzero(groups("train") == g)) for g in range(3))


def standardize(a):
    s = torch.empty_like(a)
    for ix in partitions():
        z = a[ix]
        s[ix] = (z - z.mean(0)) / z.std(0, correction=0).clamp_min(1e-8)
    return s


def unit(a):
    return a / a.square().sum(-1).mean().sqrt().clamp_min(1e-10)


def teacher_file(role, split="train"):
    if role == "teacher":
        return Path(f"run/{split}_teacher.npz")
    return Path(f"out/{split}_{role}.npz")


def margins(role):
    """Columns are the Yes minus No logits for complementary instructions."""
    if role == "self":
        head = np.load("fit/lm_head.npy").astype("d")
        scores = [cache(part)[:, -1].astype("d") @ head for part in ("train", "reverse")]
        return tensor(np.stack([scores[0], -scores[1]], axis=1))
    with np.load(teacher_file(role)) as f:
        z = tensor(f["logits"])
    return z[:, :, 1] - z[:, :, 0]


def signals(role):
    scores = margins(role)
    z = standardize(scores[:, 0] - scores[:, 1])
    p = torch.tanh(.75 * z)
    for i in partitions():
        p[i] = p[i] - p[i].mean()
    # This score design spans both raw margins and a softened difference.
    s = standardize(torch.column_stack((scores, p)))
    return p, s


def nuisance(role):
    p, s = signals(role)
    with np.load("run/train_student.npz") as f:
        length = tensor(f["lengths"]).log()
    return torch.column_stack((torch.ones_like(p), s, standardize(length)))


def matched_null(r, u, axis, seed):
    """Permute within 16 teacher score bins and reflect back to the nuisance frame.

    If U is an orthonormal basis of the fixed columns, choose reflections H_j
    to map P U[:, j] (after earlier reflections) back to U[:, j]. Prior columns
    are orthogonal to each new reflection vector and are unchanged. Thus H P
    fixes U, and preserves both R'R and U'R. No hidden label is used.
    """
    rng = np.random.default_rng(seed)
    perm = np.arange(len(r))
    for group in np.array_split(np.argsort(export_np(axis), kind="stable"), 16):
        ix = rng.permutation(group)
        perm[ix] = np.roll(ix, 1)
    assert np.all(perm != np.arange(len(r)))
    a, b = u[index(perm)].clone(), r[index(perm)].clone()
    for j in range(u.shape[1]):
        v = a[:, j] - u[:, j]
        norm = v.norm()
        if norm.item() > 1e-9:
            v = v / norm
            a -= 2 * v[:, None] * (v @ a)
            b -= 2 * v[:, None] * (v @ b)
    assert (a - u).abs().max() < 1e-8
    assert (u.T @ b - u.T @ r).abs().max() < 1e-7
    return b


def condition(v, role, strip, shuffle):
    out = torch.empty_like(v)
    nu = nuisance(role)
    for group, ix in enumerate(partitions()):
        q, _ = torch.linalg.qr(nu[ix], mode="reduced")
        z = v[ix] - v[ix].mean(0)
        if strip:
            z -= q @ (q.T @ z)
            assert (q.T @ z).abs().max() < 1e-7
        if shuffle is not None:
            z = matched_null(z, q, nu[ix, 3], shuffle + group)
        out[ix] = unit(z)
    return out


def vectors(role, kind, strip=True, shuffle=None):
    """Select same-shape learned views, with equal energy per source and tap."""
    if kind == "reverse":
        h = tensor(cache("reverse"))
        blocks = [h[:, k] for k in (1, 2, 3)]
    elif kind == "nli":
        with np.load("out/train_nli.npz") as f:
            h = tensor(f["cls"])
        blocks = [h.mean(1), (h[:, 0] - h[:, 1]).abs()]
    else:
        with np.load(teacher_file(role)) as f:
            h = tensor(f["h"])
        mean, diff = h.mean(1), (h[:, 0] - h[:, 1]) * .5
        choices = {
            "mean": [mean[:, 2]], "delta": [diff[:, 2]],
            "both": [mean[:, 2], diff[:, 2]],
            "final": [mean[:, 3], diff[:, 3]],
            "stack": [mean[:, k] for k in (1, 2, 3)],
            "all": [v[:, k] for k in (1, 2, 3) for v in (mean, diff)],
        }
        blocks = choices[kind]
    return unit(torch.cat([condition(v, role, strip, shuffle) for v in blocks], dim=1))


def hypothesis(m, dif, delta):
    """Least squares map for any unlabeled training-only target matrix."""
    return solve(m.T @ m + dif.T @ dif, m.T, delta)


def aligned(m, mapping, targets):
    """Normalize student-predicted feature energy to unit average diagonal."""
    w = mapping @ targets.to(mapping.dtype)
    return w / (m @ w).square().sum(-1).mean().sqrt().clamp_min(1e-10)
