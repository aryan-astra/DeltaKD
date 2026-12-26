"""Change projected example pairing while preserving the entire feature Gram matrix."""
from pathlib import Path
import json
import time

import numpy as np
import torch

from registry import LOCK
from restore_study import fingerprint
from score_basis import score_matrix
from score_study import coefficients, folded, panel
from student_space import (arrays, draws, export_np, REPEATS, BUDGETS, cache)
from transfer import Transfer, Recipe
from views import nuisance, partitions, aligned, vectors

SEEDS = (18803,27109,42251)
FAMILIES = ("spectrum", "restricted")
ROOT = Path("fit/spectrum")
OUT = Path("out/spectrum")


def bands(singular):
    a = 0
    while a<len(singular):
        b = a+1
        while (b<min(a+64,len(singular)) and singular[b]>=singular[a]/2 and
               singular[b]>singular[0]*1e-10):
            b+=1
        yield slice(a,b)
        a = b


def mix(s, fixed, seed):
    gen = torch.Generator(device=s.device).manual_seed(seed)
    rot = torch.eye(len(s),dtype=s.dtype,device=s.device)
    total = 0
    for ix in bands(s):
        n = ix.stop-ix.start
        if n<2 or s[ix][-1]<=s[0]*1e-10:
            continue
        assert s[ix][0]<=2*s[ix][-1]
        if fixed is not None:
            z,vals,_ = torch.linalg.svd(fixed[ix],full_matrices=True)
            rank = int((vals>1e-11*vals[0]).sum())
            z = z[:,rank:]
        else:
            z = rot[ix,ix].clone()
        dim = z.size(1)
        if not dim:
            continue
        normal = torch.randn((dim,dim),dtype=s.dtype,device=s.device,generator=gen)
        q,r = torch.linalg.qr(normal)
        haar = q*r.diagonal().sign()
        rot[ix,ix] += z@(haar-torch.eye(dim,dtype=s.dtype,device=s.device))@z.T
        total += dim
    err = (rot.T @ rot - torch.eye(len(s),dtype=s.dtype,device=s.device)).abs().max()
    assert err<1e-9 and total>0
    if fixed is not None:
        assert (rot@fixed-fixed).abs().max()<1e-7
    return rot, total, float(err)


def conditioning(t):
    cols = []
    for ix in partitions():
        local = nuisance("teacher")
        c = torch.zeros_like(local)
        c[ix] = local[ix]
        cols.append(c)
    return torch.column_stack([*cols,t.x@t.bs,t.x@t.base])


def check_design(t, m, reference, samples):
    with np.load("fit/low/aligned.npz") as z:
        w = t.fit(m, samples[64][:2], reference)
        gap = np.max(np.abs(export_np(w)-z["w"][:,32:34]))
        assert gap < 1e-8
        return float(gap)


def run():
    start = time.monotonic()
    assert not LOCK.exists()
    ROOT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    recipe = Recipe("aligned",2.,.25,hidden=10.,kind="stack",residual=False)
    t = Transfer(arrays(), 20, "teacher", .05)
    t.bs = aligned(t.m, t.j, score_matrix("teacher","balanced"))
    b = aligned(t.m, t.j, vectors("teacher","stack",False))
    u,s,vt = torch.linalg.svd(t.x, full_matrices=False)
    # fp16 backbone information is represented in float64 throughout these checks.
    assert s[-1]>s[0]*1e-12
    assert (t.x-(u*s)@vt).abs().max()<1e-8
    baseline = s[:,None]*(vt@b)
    gram = baseline@baseline.T
    c = conditioning(t)
    nuisance_coeff = u.T @ c
    constraints = nuisance_coeff.T @ baseline
    samples = draws(REPEATS)
    reference = (t.x+10*(u@gram/s)@vt)/11
    gap = check_design(t,recipe,reference,samples)
    n = len(s)
    dims = float(gram.trace().square() / gram.square().sum())
    report = dict(effective_dimension=dims, replay_change=gap, singular_min=float(s[-1]),
                  singular_max=float(s[0]), bands=[[i.start,i.stop] for i in bands(s)],
                  plan=fingerprint("SPECTRUM.md"), records={})
    np.savez(ROOT / "basis.npz", singular=export_np(s), v=export_np(vt))
    print("Ready",round(time.monotonic()-start,1),dims,gap,flush=True)
    for family in FAMILIES:
        for seed in SEEDS:
            name = family+str(seed)
            rot, total, error = mix(s, nuisance_coeff if family=="restricted" else None, seed)
            rotated = rot@gram@rot.T
            # Check exact Gram invariance via orthogonality and a second, direct probe.
            proj = baseline[:, ::127]
            r = rot @ proj
            sketch = float((r.T@r-proj.T@proj).abs().max())
            assert sketch<1e-7
            new_dim = float(rotated.trace().square() / rotated.square().sum())
            assert abs(new_dim-dims) < 1e-7
            assoc_error = float(((nuisance_coeff.T@rot)@baseline-constraints).abs().max())
            if family=="restricted":
                assert assoc_error<1e-7
            change = float((gram-rotated).norm()/gram.norm())
            assert change>1e-3
            xa = (t.x+10*(u@rotated/s)@vt)/11
            ws = torch.cat([t.fit(recipe, sub, xa) for draw in samples.values()
                            for sub in draw.split(2)],dim=1)
            assert torch.isfinite(ws).all() and ws.shape==(n,96)
            path = ROOT/(name+".npz")
            # Save only the nonzero blocks of R using their exact boundaries in the report.
            np.savez(path, w=export_np(ws), scale=export_np(t.scale.scale[:,:2]),
                     mode=t.scale.mode, center=export_np(t.scale.center[:,:2]),
                     rotation=export_np(torch.cat([rot[ix,ix].reshape(-1) for ix in bands(s)])))
            report["records"][name]=dict(seed=seed, family=family, movable=total, orth_error=error,
                  dimension=new_dim, gram_err=sketch, association_error=assoc_error, relative_change=change,
                  sha256=fingerprint(path))
            print(name,change,assoc_error,round(time.monotonic()-start,1),flush=True)
            del xa, ws, rot, rotated
    return report


def score(report):
    dom = panel()
    raw = cache("panel","out").astype("d").reshape(len(dom),-1)
    for name,q in report["records"].items():
        path = ROOT/(name+".npz")
        assert fingerprint(path)==q["sha256"]
        with np.load(path) as f:
            w,b = coefficients(f)
        values = folded(raw,w,b,dom).T.reshape(3,32,len(dom))
        dest = OUT/path.name
        np.savez(dest,panel=values)
        q["scores"] = fingerprint(dest)
    with (OUT/"index.json").open("x") as f:
        json.dump(report,f,indent=2,sort_keys=True)


if __name__=="__main__":
    score(run())
