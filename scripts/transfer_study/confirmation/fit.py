"""Rebuild the two readouts from cached layers, then fold the mixture into one vector."""
import json
import sys
import time
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import torch

from confirmation.common import (DATA, CACHE, PRED, CODE, SEEDS, LEVELS, GROUPS, read, save, digest,
                                 bind, check, check_key, cohorts, domains)
from confirmation.reliability import reliability

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float64
ARMS = ("aligned","score","score_matched","hidden_only","gold")
N = 4608
D = 2048


def tensor(x):
    return torch.as_tensor(x,dtype=DTYPE,device=DEVICE)


def cpu(x):
    return x.detach().cpu().numpy()


def solve(mat,rhs,penalty):
    a=(mat+mat.mT)/2
    a.diagonal(dim1=-2,dim2=-1).add_(penalty)
    return torch.cholesky_solve(rhs,torch.linalg.cholesky(a))


def inputs(pool):
    if pool=="existing":
        names=("run/train.json","run/train_student.npz","run/reverse_student.npz","run/train_teacher.npz")
    else:
        names=(DATA/(pool+".json"),CACHE/(pool+"_student.npz"),CACHE/(pool+"_reverse.npz"),
               CACHE/(pool+"_teacher.npz"))
    rec=read(names[0])
    assert len(rec)==N
    g=domains(rec)
    y=np.array([2*r["y"]-1 for r in rec])
    with np.load(names[1]) as f, np.load(names[2]) as z:
        a,b=(tensor(v["states"][:,:2]) for v in (f,z))
    with np.load(names[3]) as t:
        raw=t["logits"].astype("d")
        h=tensor(t["h"][:,:,1:4]).mean(1)
    assert a.shape==b.shape==(N,2,1024)
    assert h.shape==(N,3,2048) and raw.shape==(N,2,2)
    return g,y,a,b,h,raw[:,:,1]-raw[:,:,0],bind(names)


def draws(g,y,seed):
    gen=np.random.default_rng(seed)
    bins=[gen.permutation(np.flatnonzero((g==i)&(y==target))) for i in range(3) for target in (-1,1)]
    assert all(len(x)==768 for x in bins)
    return np.stack(bins,axis=1).ravel()


def transform(a,b,g):
    h=torch.cat([a,b],0)
    both=torch.tensor(np.r_[g,g],device=DEVICE)
    mean,scale=[],[]
    for k in range(4):
        v=h[both==k] if k<3 else h
        mu=v.mean(0)
        mean.append(mu)
        scale.append(((v-mu).square().sum(-1).mean(0)*2).sqrt())
    mu,s=torch.stack(mean),torch.stack(scale)[:,:,None]
    ix=torch.tensor(g,device=DEVICE)
    x,r=[((v-mu[ix])/s[ix]).reshape(N,D) for v in (a,b)]
    gt=a.mean(0)
    gs=((a-gt).square().sum(-1).mean(0)*2).sqrt()[:,None]
    return x,r,((a-gt)/gs).reshape(N,D),dict(center=cpu(mu),scale=cpu(s),gold_center=cpu(gt),gold_scale=cpu(gs))


def make_targets(h,s,g):
    hidden=torch.empty_like(h)
    score=torch.empty_like(s)
    target=torch.empty_like(s[:,0])
    for k in range(3):
        ix=torch.tensor(np.flatnonzero(g==k),device=DEVICE)
        v=h[ix]-h[ix].mean(0)
        hidden[ix]=v/(3*v.square().sum(-1).mean(0)).sqrt()[:,None]
        z=torch.column_stack((s[ix,0]-s[ix,1],s[ix,0]+s[ix,1]))
        score[ix]=(z-z.mean(0))/z.std(0,correction=0).clamp_min(1e-8)
        p=torch.tanh(.75*score[ix,0])
        target[ix]=p-p.mean()
    return hidden.reshape(N,-1),score,target[:,None]


def objective(x,r,h,s,p):
    # Independent normal equations directly in the two input matrices.
    m=(x+r)/2
    j=solve((x.T@x+r.T@r)/2,m.T,.05)
    prior=j@p
    def xa(source):
        b=j@source
        b=b/(m@b).square().sum(1).mean().sqrt()
        return (x+10*(x@b)@b.T)/11
    return prior,xa(h),xa(s)


def fit_part(x,xa,p,lam,ix,selected):
    labels=tensor(selected)[:,:,None]
    q=torch.tensor(ix,device=DEVICE)
    a=x[q]
    v=xa[q]
    alpha=solve(a@v.mT,labels-a@p,lam)
    w=p+v.mT@alpha
    err=lam*(w-p)+v.mT@(a@w-labels)
    assert err.abs().max()<1.e-8
    return w[:,:,0].T


def teacher_fit(g,s,idx,selected):
    params=np.empty((3,3,len(idx)))
    for k in range(3):
        base=s[g==k]
        mu,sd=base.mean(0),base.std(0)
        for j,(ix,ys) in enumerate(zip(idx,selected,strict=True)):
            group=g[ix]==k
            x=(s[ix[group]]-mu)/sd
            model=LogisticRegression(C=1.,tol=1e-10,max_iter=1000).fit(x,ys[group])
            coef=model.coef_[0]/sd
            params[k,:,j]=np.r_[coef,model.intercept_[0]-coef@mu]
    return params


def compute(pool):
    warnings.simplefilter("error",ConvergenceWarning)
    torch.set_num_threads(2)
    PRED.mkdir(exist_ok=True,parents=True)
    dest=PRED/(pool+"_weights.npz")
    info=dest.with_suffix(".json")
    if info.exists():
        audit=read(info)
        check(audit["sources"])
        assert audit["sha256"]==digest(dest)
        return
    start=time.monotonic()
    if DEVICE=="cuda":
        torch.cuda.reset_peak_memory_stats()
    g,y,a,b,h,s,files=inputs(pool)
    files.update(bind([CODE/"fit.py",CODE/"reliability.py",CODE/"common.py",CODE/"PLAN.md"]))
    seeds=np.array(SEEDS)+(0 if pool=="existing" else 10000*int(pool.split("_")[-1]))
    order=np.stack([draws(g,y,int(seed)) for seed in seeds])
    x,r,gold,data=transform(a,b,g)
    data.update(order=order,seeds=seeds,teacher_mean=np.stack([s[g==k].mean(0) for k in range(3)]))
    p,hx,sx=objective(x,r,*make_targets(h,tensor(s),g))
    models={
        "aligned":(x,hx,.25*p,2.), "score":(x,sx,1.5*p,.5),
        "score_matched":(x,sx,.25*p,2.), "hidden_only":(x,hx,0.*p,2.),
        "gold":(gold,gold,0.*p,.1)}
    checks={}
    for n in LEVELS:
        assigned=order[:,:3*n]
        target=y[assigned]
        count,q=reliability(s,g,assigned,target)
        data[f"q_{n}"]=q
        data[f"ok_{n}"]=count
        data[f"calibrated_{n}"]=teacher_fit(g,s,assigned,target)
        for name,args in models.items():
            w=torch.cat([fit_part(*args,assigned[i:i+4],target[i:i+4])
                         for i in range(0,len(assigned),4)],dim=1)
            assert w.shape==(D,len(seeds))
            tag=name+"_"+str(n)
            data[tag]=cpu(w)
            pred=args[0]@w
            rms=[pred[torch.tensor(g==k,device=DEVICE)].square().mean(0).sqrt() for k in range(3)]
            data[tag+"_rms"]=cpu(torch.stack(rms+[pred.square().mean(0).sqrt()]))
            if pool=="existing":
                ix=LEVELS.index(n)*len(seeds)
                original=Path("fit/low",name+".npz")
                files[str(original)]=digest(original)
                with np.load(original) as ref:
                    baseline=ref["w"][:,ix:ix+len(seeds)]
                gap=float(abs(baseline-data[tag]).max())
                checks[tag]=gap
                assert gap<1e-8,(tag,gap)
        if pool=="existing":
            with np.load("fit/draws.npz") as f:
                assert np.array_equal(assigned,f[str(n)])
            teacher=Path("grades/context_teacher.npz")
            files[str(teacher)]=digest(teacher)
            with np.load(teacher) as f:
                previous=f["params"][LEVELS.index(n),:,:3,:].transpose(1,2,0)
            assert np.allclose(previous,data[f"calibrated_{n}"],atol=1e-9,rtol=0.)
        print(pool,n,"mean score weights",q.mean(0).round(4),flush=True)
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(dest,**data)
    report=dict(sources=files,sha256=digest(dest),seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if DEVICE=="cuda" else None,
                precision=str(DTYPE),device=DEVICE,original_max_abs=checks)
    save(info,report)
    print(pool,"verified",round(report["seconds"],2),max(checks.values(),default=None),flush=True)


if __name__=="__main__":
    check_key()
    for pool in sys.argv[1:] or cohorts():
        assert pool in cohorts()
        compute(pool)
