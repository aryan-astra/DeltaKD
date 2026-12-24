"""Stronger matched-budget comparisons. Select settings without test outcomes."""
import json
import time
import numpy as np

from data import ROOT, digest, save
from grade import export, bootstrap, outcomes
from signals import load, adjust, labels, normalize, target
from learn import features, project, GRID

SEEDS=(17,42,73,101,432)
NAMES=('aligned','teacher_scores','self_scores','labels')
SETTINGS=GRID + [(4.,.15),(4.,2.),(4.,20.),(4.,200.),(4.,2000.)]


def sweep(g,y):
    n,r,k,d=g.shape
    a=g.mean(1).reshape(-1,d)
    dev=(g-g.mean(1,keepdims=True)).reshape(-1,d)
    between=a.T@a/(n*k)
    within=dev.T@dev/(n*k*r)
    rhs=a.T@y.reshape(n*k,-1)/(n*k)
    pairs=[]
    for gamma,lam in SETTINGS:
        mat=between+gamma*within+lam*np.eye(d)
        # Jointly solve for the raw letter column of the inverse. A rank-one
        # update removes the ridge cost on that coefficient in the second fit.
        joint=np.column_stack([rhs,np.eye(d,1,k=1-d)])
        sol=np.linalg.solve(mat,joint)
        base=sol[:,:-1]
        u=sol[:,[-1]]
        denom=1-lam*u[-1,0]
        if denom<=0:
            raise ArithmeticError("Nonpositive update")
        free=base+lam*u@base[[-1]]/denom
        pairs.extend([base,free])
    return np.array(pairs,dtype='f')


def fit():
    if (ROOT/'matched.npz').exists():
        raise FileExistsError('Existing comparison')
    start=time.monotonic()
    x,l=features('train')
    h,t=load('train','teacher')
    v,_=features('validation')
    gold=labels('train')
    dev=labels('validation')
    models=[]
    outputs=[]
    for seed in SEEDS:
        idx=np.random.default_rng(seed).permutation(len(x))[:512]
        a,conf,avg=project(h[idx],t[idx])
        Y=np.stack((a*(.25+conf[:,None]),avg,target(l[idx]),
                    np.eye(4,dtype='f')[gold[idx]]-.25),-1)
        g,b,sd=normalize(x[idx])
        w=sweep(g,Y)
        linear=w.transpose(1,0,2).reshape(len(sd),-1)/sd[:,None]
        offset=b@linear
        models.append((linear,offset))
        p=v@linear-np.stack([np.roll(offset,r,axis=0) for r in range(4)])
        stat=(p.argmax(2)==dev[:,None,None]).mean((0,1))
        outputs.append(stat.reshape(len(SETTINGS)*2,len(NAMES)))
        print('Trained subset',seed,flush=True)
    results=np.array(outputs)
    best=results.mean(0).argmax(0)
    vanilla=2*results.mean(0)[::2].argmax(0)
    chosen=np.r_[best,vanilla]*len(NAMES)+np.tile(np.arange(len(NAMES)),2)
    print('Validation selected',best,vanilla)
    w,b=map(np.column_stack,zip(*[(u[:,chosen],c[:,chosen]) for u,c in models]))
    np.savez(ROOT/'matched.npz',w=w,b=b,dev=results,best=best,standard=vanilla,
             seeds=SEEDS,settings=SETTINGS,names=NAMES)
    save(ROOT/'matched_lock.json',dict(seconds=time.monotonic()-start,model=digest(ROOT/'matched.npz'),
         source=digest(ROOT/'lock.json'),plan=digest(ROOT/'story_plan.json')))
