"""Reconstruct three DeltaKD heads from training-only tensors and 192 class labels."""
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.integrate import quad
from scipy.stats import beta


def standardize(x):
    return (x-x.mean(0))/x.std(0)


def train(data):
    # Frozen student features in the two text orders. Shape [pairs, taps, width].
    a=data["student"].astype("d")
    r=data["reversed"].astype("d")
    g=data["source"]
    ids=data["selected"]
    y=data["response"].astype("d")
    assert a.shape==r.shape==(4608,2,1024) and len(ids)==len(y)==192
    assert len(set(ids))==len(ids) and np.isin(y,[-1,1]).all()
    assert all(np.count_nonzero(g[ids]==k)==64 for k in range(3))
    domains=[g==k for k in range(3)]+[np.ones(len(g),bool)]
    center,scale=[],[]
    for use in domains:
        both=np.concatenate((a[use],r[use]))
        mu=both.mean(0)
        center.append(mu)
        scale.append(np.sqrt(2*((both-mu)**2).sum(2).mean(0)))
    mu=np.asarray(center)
    sd=np.asarray(scale)[:,:,None]
    x,xr=[((t-mu[g])/sd[g]).reshape(len(g),-1) for t in (a,r)]

    # The teacher read two complementary prompts on the entire training pool.
    h=data["teacher"].astype("d").mean(1)
    raw=data["teacher_scores"].astype("d")
    assert h.shape==(4608,3,2048) and raw.shape==(4608,2,2)
    margins=raw[:,:,1]-raw[:,:,0]
    contrast=margins[:,0]-margins[:,1]
    scores=np.empty_like(margins)
    prior=np.empty(len(h))
    wins=[]
    for k,use in enumerate(domains[:3]):
        block=h[use]-h[use].mean(0)
        h[use]=block/np.sqrt(3*(block**2).sum(2).mean(0))[:,None]
        scores[use]=standardize(np.column_stack((contrast[use],margins[use].sum(1))))
        softened=np.tanh(.75*scores[use,0])
        prior[use]=softened-softened.mean()
        take=g[ids]==k
        wins.append(np.count_nonzero((scores[ids[take],0]>0)==(y[take]>0)))

    # Solve the alignment from scratch on Colab. No test pair participates.
    m=(x+xr)/2
    d=(x-xr)/2
    identity=np.eye(x.shape[1])
    j=solve(m.T@m+d.T@d+.05*identity,m.T,assume_a="pos")
    def learn(target,prior_scale,penalty):
        w0=prior_scale*(j@prior)
        b=j@target
        b/=np.sqrt(np.mean(np.sum((m@b)**2,axis=1)))
        # Only the assigned rows need this product. Its width stays 2,048.
        z=x[ids]
        za=(z+10*(z@b)@b.T)/11
        correction=solve(z@za.T+penalty*np.eye(len(y)),y-z@w0,assume_a="pos")
        w=w0+za.T@correction
        derivative=penalty*(w-w0)+za.T@(z@w-y)
        assert np.max(abs(derivative))<1.e-8
        # Fold source normalization into four possible copies of the trained head.
        vec=w.reshape(1,2,1024)/sd
        bias=-(vec*mu).sum((1,2))
        folded=np.column_stack((vec.reshape(4,-1),bias))
        rms=np.array([np.sqrt(np.mean((x[u]@w)**2)) for u in domains])
        return folded,rms
    feature,rh=learn(h.reshape(len(h),-1),.25,2.)
    score,rs=learn(scores,1.5,.5)

    # Use independent numerical integration to reproduce the train-only mixing weights.
    distributions=[beta(1+k,65-k) for k in wins]
    q=[]
    for i in range(3):
        def prob(v):
            return distributions[i].pdf(v)*distributions[i-1].cdf(v)*distributions[i-2].cdf(v)
        value,error=quad(prob,0.,1.,epsrel=1e-12,epsabs=1e-12)
        assert error<1e-9
        q.append(value)
    assert abs(sum(q)-1)<1e-9
    weight=np.asarray(q+[1/3])[:,None]
    combined=(1-weight)*feature/rh[:,None]+weight*score/rs[:,None]
    heads={"aligned":feature,"score":score,"adaptive":combined}
    assert all(t.shape==(4,2049) and np.isfinite(t).all() for t in heads.values())
    return heads,dict(correct=[int(v) for v in wins],weights=q)


def export(heads,dest):
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    for k,w in heads.items():
        np.savez(dest/(k+".npz"),depth=20,w=w[:,:-1],bias=w[:,-1])
    return dest
