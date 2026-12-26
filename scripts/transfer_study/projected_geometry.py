"""Measure training geometry and the control invariants without any task labels."""
import gc
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from student_space import arrays, design, export_np, tensor
from score_basis import score_matrix
from views import aligned, vectors, hypothesis, partitions, nuisance
from registry import DIR


def diagnostic(x, j, gram, y, span, length):
    b = aligned(x, j, y)
    # With G=X'X/n and C=BB', tr(GC)=1 after normalization. The inverse
    # participation ratio of the projected targets is tr(GC)^2/tr(GCGC).
    c = b @ b.T
    g = gram @ c
    energy = float(g.trace())
    dim = energy**2/float((g*g.T).sum())
    assert abs(energy-1.)<1e-8 and dim >= 1.-1e-8
    energy_score = float(((span.T @ x) @ b).square().sum()/len(x))
    energy_nuisance = float(((length.T @ x) @ b).square().sum()/len(x))
    assert -1e-9 <= energy_score <= 1.+1e-9
    return dict(target_columns=y.shape[1], projected_trace=energy, effective_dimension=dim,
                predicted_score_span=energy_score, nuisance_span=energy_nuisance)


def null_check(real, permuted, frame):
    assert real.shape==permuted.shape
    # Quadratic check through 12 fixed random dense projection directions per source.
    rng = torch.Generator(device=real.device).manual_seed(6031)
    z = torch.randn((real.shape[1],12), device=real.device,dtype=real.dtype,generator=rng)
    cov, residual = [], []
    for ix in partitions():
        a,b = real[ix] @ z, permuted[ix] @ z
        cov.append(float((a.T@a-b.T@b).abs().max()))
        residual.append(float((frame[ix].T @ (real[ix]-permuted[ix])).abs().max()))
    assert max(cov)<1e-6 and max(residual)<1e-7
    return dict(sketch_cov_max=max(cov), score_inner_product_max=max(residual),
                relative_change=float((real-permuted).norm()/real.norm()))


def run():
    t0 = time.monotonic()
    x, d, _, _ = design(arrays(), "group", 20, "both")
    j = hypothesis(x, d, .05)
    del d
    gram = x.T@x/len(x)
    result = []
    for role in ("teacher","own","large"):
        frame = nuisance(role)
        score = score_matrix(role,"balanced")
        span, _ = torch.linalg.qr(x @ (j @ score), mode="reduced")
        uq = []
        for ix in partitions():
            u = torch.zeros_like(frame)
            u[ix] = frame[ix]
            uq.append(u)
        q, _ = torch.linalg.qr(torch.cat(uq,1), mode="reduced")
        r = diagnostic(x, j, gram, score, span, q)
        assert abs(r["predicted_score_span"]-1)<1e-7 and r["effective_dimension"]<=2.+1e-7
        result.append(dict(role=role, condition="score",**r))
        target = vectors(role,"stack",strip=False)
        r = diagnostic(x, j, gram, target, span, q)
        result.append(dict(role=role, condition="aligned",**r))
        if role!="own":
            for k in (3301,7601,12101):
                shuffled = vectors(role,"stack",strip=False,shuffle=k)
                r = diagnostic(x,j,gram,shuffled,span,q)
                r.update(null_check(target,shuffled,frame))
                result.append(dict(role=role, condition=f"null{k}",**r))
                del shuffled
        del target
        gc.collect()
        print(role, round(time.monotonic()-t0,1),flush=True)
    t = pd.DataFrame(result)
    t.to_csv(DIR/"geometry.csv",index=False)
    print(t.round(5).to_string(index=False))


if __name__=="__main__":
    run()
