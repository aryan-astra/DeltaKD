"""Train-only weights for mixing two linear classifiers without a second forward pass."""
from functools import lru_cache

import numpy as np
from scipy.special import betainc, betaln, roots_legendre


@lru_cache(maxsize=3)
def rule(n):
    # A beta density with these integer counts has degree n. Each competing CDF
    # has degree n+1. An m-node Gauss-Legendre rule integrates degree 2m-1.
    m = (3*n+4)//2
    q,w=roots_legendre(m)
    return (q+1)*.5,w*.5


def rank_probability(success,n):
    """Return the chance each source ranks first in a smoothed training reliability model.

    The final axis has the three equally sampled sources. This is a mixing rule.
    It is not an inference about true label noise or teacher calibration.
    """
    k=np.asarray(success)
    if k.shape[-1:]!=(3,) or n<=0 or not np.issubdtype(k.dtype,np.integer):
        raise ValueError("Expected three integer counts of correct training predictions")
    if k.min()<0 or k.max()>n:
        raise ValueError("Counts outside [0,n]")
    q,w=rule(n)
    a,b=k[...,None]+1,n-k[...,None]+1
    pdf=np.exp((a-1)*np.log(q)+(b-1)*np.log1p(-q)-betaln(a,b))
    cdf=betainc(a,b,q)
    out=(w*pdf*np.roll(cdf,1,axis=-2)*np.roll(cdf,-1,axis=-2)).sum(-1)
    assert np.isfinite(out).all() and out.min()>=0
    assert np.max(abs(out.sum(-1)-1))<1.e-9
    return out/out.sum(-1,keepdims=True)


def reliability(margins,train_groups,indices,selected_y):
    """Do not give the estimator access to any labels beyond its assigned rows."""
    n=indices.shape[1]//3
    direction=margins[:,0]-margins[:,1]
    mean=np.array([direction[train_groups==k].mean() for k in range(3)])
    domains=train_groups[indices]
    ok=((direction[indices]-mean[domains])>0)==(selected_y>0)
    assert np.array_equal(selected_y.shape,indices.shape)
    assert all(np.all((domains==k).sum(1)==n) for k in range(3))
    c=np.stack([(ok&(domains==k)).sum(1) for k in range(3)],axis=1)
    return c,rank_probability(c,n)


def blend(a,b,p):
    """Blend source-specific, RMS-standardized coefficients. Average for a new source."""
    if a.shape!=b.shape or a.shape[0]!=4 or a.ndim!=3:
        raise ValueError("Expected a pair of [4,d,draw] coefficient arrays")
    if p.shape!=(a.shape[-1],3) or not (np.isfinite(p).all() and 0<=p.min()<=p.max()<=1):
        raise ValueError("Expected one weight per draw and source")
    r=np.column_stack((p,p.mean(1)))[:,None,:].T
    return a*(1-r)+b*r
