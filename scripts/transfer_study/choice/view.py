"""Choice-level contributions of the last-token hidden vector to each answer letter."""
from pathlib import Path

import numpy as np
import torch

from choice.data import ROOT, DATASETS, COUNT
from components import read
from restore_study import fingerprint
from student_space import tensor, index
from views import matched_null, unit


def get(role, g, split):
    p = ROOT / "cache" / f"{role}_{g}_{split}.npz"
    info = read(p.with_suffix(".json"))
    assert info["sha256"] == fingerprint(p)
    assert info["src"] == fingerprint(ROOT / f"{g}_{split}.json")
    with np.load(p) as z:
        return {k: tensor(z[k]) for k in z.files}


def shift(q):
    """Return the second order to the original identities. Option 0 was displayed last."""
    return torch.roll(q, 1, dims=1)


def centered(z):
    return z - z.mean(1, keepdim=True)


def unitvar(x):
    return x / x.square().mean().sqrt().clamp_min(1e-10)


def direct(data, mu=None):
    l = data["logits"]
    if mu is None:
        mu = l.mean(0)
    z = l-mu[None]
    return centered(z[:, 0]), shift(centered(z[:, 1])), mu


def views(role, g, taps, train, valid=None):
    """Subtract train offsets, then undo option rotation. Keep all taps in the same order."""
    k = DATASETS[g][2]
    with np.load(ROOT / "cache" / f"{role}_letters.npz") as f:
        raw = tensor(f["w"][:k])
    w = raw-raw.mean(0)
    n = len(taps)
    outputs = [[] for _ in range(4)]
    norm_data, audit = {}, []
    for j in taps:
        mu = train["h"][:, :, j].mean(0)

        def vectors(d):
            h = d["h"][:, :, j] - mu[None]
            a = h[:, 0, None, :] * w
            b = shift(h[:, 1, None, :] * w)
            if j == 3:
                z, q, _ = direct(d, train["logits"].mean(0))
                err = max(float((a.sum(2)-z).abs().max()), float((b.sum(2)-q).abs().max()))
                assert err < 5e-4
                audit.append(err)
            return a, b

        a, b = vectors(train)
        scale = ((a.square().sum(-1).mean() + b.square().sum(-1).mean()) * (n/2)).sqrt()
        norm_data[f"center{j}"] = mu
        norm_data[f"scale{j}"] = scale
        for i, val in enumerate([a, b] + (list(vectors(valid)) if valid is not None else [])):
            outputs[i].append(val.flatten(0, 1) / scale)
    out = tuple(torch.cat(elements, dim=1) for elements in outputs if elements)
    return out, norm_data, audit


def target_view(data):
    a, b, _ = direct(data)
    diff = unitvar((a+b)/2)
    other = unitvar((a-b)/2)
    p = centered(torch.tanh(.75 * diff))
    feature = torch.stack([diff, other], 2).flatten(0, 1)
    # Fix the nuisance span across *entire questions*, including both centered
    # scores per option and the actual soft target seen during learning.
    lengths = data["lengths"].log()
    # Keep the span, including when both orders have exactly the same length.
    u = torch.column_stack([torch.ones_like(diff[:, 0]), a[:, :-1], b[:, :-1], p[:, :-1], lengths])
    v, s, _ = torch.linalg.svd(u, full_matrices=False)
    nuisance = v[:, s > s[0]*1e-10]
    return p.flatten(), unit(feature), nuisance, diff.max(1).values


def null(h, frame, sorting, seed):
    x = h.reshape(COUNT, -1)
    out = matched_null(x, frame, sorting, seed)
    # A few dense projections check the preserved covariance without a D^2 allocation.
    rng = torch.Generator(device=x.device).manual_seed(255)
    z = torch.randn((x.shape[1], 6), device=x.device, dtype=x.dtype, generator=rng)
    a, b = x @ z, out @ z
    assert torch.allclose(a.T @ a, b.T @ b, atol=1e-7, rtol=1e-8)
    return out.reshape_as(h)
