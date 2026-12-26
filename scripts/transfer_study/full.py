"""Full-supervision ablations with fixed settings, including order and feature controls."""
from pathlib import Path
import json
import time

import torch
import numpy as np

from student_space import (arrays, design, labels, groups, tensor, index, solve, export_np)
from views import signals, hypothesis, vectors, aligned
from score_basis import score_matrix
from restore_study import fingerprint

FOLDER = Path("fit/full")


def emit(name, s, w, v):
    assert w.ndim == 2 and torch.isfinite(w).all()
    np.savez(FOLDER / (name+".npz"), w=export_np(w), center=export_np(s.center[:, :s.size]),
             scale=export_np(s.scale[:, :s.size]), mode=s.mode, dev=export_np(v @ w))
    acc = (((v @ w)[:, 0] > 0) == (tensor(labels("dev")) > 0)).double().mean().item()
    print(name, round(acc*100, 3), flush=True)


def wrong_order(m, d, y):
    rng = np.random.default_rng(70103)
    perm = np.arange(len(y))
    g = groups("train")
    for k in range(3):
        for c in [-1, 1]:
            ix = rng.permutation(np.flatnonzero((export_np(y[:, 0]) == c) & (g == k)))
            perm[ix] = np.roll(ix, 1)
    assert (perm != np.arange(len(y))).all()
    assert np.array_equal(g[perm], g) and torch.equal(y[index(perm)], y)
    np.save("fit/order_permutation.npy", perm)
    broken = (m + d - (m - d)[index(perm)]) / 2
    # Preserve the trace of the extra quadratic penalty as well as both labeled sets.
    return broken * (d.norm() / broken.norm())


def full():
    FOLDER.mkdir(exist_ok=True)
    data = arrays()
    y = tensor(labels("train"))[:, None]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for depth in (14, 20, 25, 28):
        m, d, v, s = design(data, "pool", depth, "both")
        g = m.T @ m + d.T @ d
        b = m.T @ y
        reg = g + 3*d.T @ d
        emit(f"ordered{depth}", s, solve(reg, b, .025), v)
        if depth == 25:
            emit("ordinary", s, solve(g, b, .025), v)
            fake = wrong_order(m, d, y)
            emit("fake_order", s, solve(g + 3*fake.T @ fake, b, .025), v)
            # Keep identical normalization when using only the original view.
            a = m + d
            emit("one_order", s, solve(a.T @ a, a.T @ y, .025), v)
        if depth in (20, 28):
            a, _, q, sc = design(data, "group", depth, "original")
            emit(f"original{depth}", sc, solve(a.T @ a, a.T @ y, .5), q)
    m, d, v, s = design(data, "pool", 25, "both")
    j = hypothesis(m, d, .05)
    reg = m.T @ m + 4*d.T @ d
    eye = torch.eye(len(reg), device=m.device, dtype=m.dtype)
    for role in ("teacher", "large"):
        p, _ = signals(role)
        base = .25 * (j @ p[:, None])
        e = m.T @ y - reg @ base
        emit(role+"_prior", s, base + solve(reg, e, .025), v)
        soft = solve(reg, m.T @ (.75*y + .25*p[:, None]), .025)
        emit(role+"_blend", s, soft, v)
        for kind in ("score", "aligned", "null"):
            if kind == "score":
                target = score_matrix(role, "balanced")
            else:
                target = vectors(role, "stack", False, 3301 if kind == "null" else None)
            h = aligned(m, j, target)
            cov = (eye + 10*h @ h.T) / 11
            inv = solve(cov, eye)
            result = base + solve(reg + .025 * inv, e)
            assert (reg @ result - m.T @ y + .025 * inv @ (result-base)).abs().max() < 1e-7
            emit(role+"_"+kind, s, result, v)
    report = dict(seconds=time.monotonic()-start, gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                  models={p.name: fingerprint(p) for p in sorted(FOLDER.glob("*.npz"))})
    assert len(report["models"]) == 19
    Path("fit/full.json").write_text(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    full()
