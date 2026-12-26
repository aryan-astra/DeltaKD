"""Produce a folded single-pass head per source. Guards have no access to test labels."""
from pathlib import Path

import numpy as np

from confirmation.common import (PRED, CACHE, CODE, LEVELS, SEEDS, GROUPS, check, digest, read, save, bind,
                                 check_key, cohorts)
from confirmation.reliability import blend


BASE = ("aligned","score","score_matched","hidden_only","gold")
MIX = ("adaptive","third","half","scores_adaptive","lookup","cycle1","cycle2","hard")
METHODS = BASE + MIX
RELEASE = ("adaptive","score","aligned","third")
WIDTH = 2048


def arrays(data,name):
    return np.concatenate([data[f"{name}_{b}"] for b in LEVELS],axis=1)


def fold(raw,mean,scale):
    coef=raw.reshape(1,2,1024,-1)/scale[:,:,:,None]
    bias=-(coef*mean[:,:,:,None]).sum((1,2))
    return np.concatenate((coef.reshape(len(scale),WIDTH,-1),bias[:,None,:]),axis=1)


def classifier(data,key):
    if key=="gold":
        w=fold(arrays(data,key),data["gold_center"][None],data["gold_scale"][None])
        return np.repeat(w,4,axis=0)
    return fold(arrays(data,key),data["center"],data["scale"])


def gates(data):
    prob=np.vstack([data[f"q_{n}"] for n in LEVELS])
    correct=np.vstack([data[f"ok_{n}"] for n in LEVELS])
    mask=correct==correct.max(1,keepdims=True)
    return dict(adaptive=prob,third=np.full_like(prob,1/3),half=np.full_like(prob,.5),
                scores_adaptive=prob,lookup=np.tile([0.,0.,1.],(len(prob),1)),
                cycle1=np.roll(prob,1,axis=1),cycle2=np.roll(prob,-1,axis=1),
                hard=mask/mask.sum(1,keepdims=True))


def normalizers(data,key):
    rms=np.column_stack([data[f"{key}_{n}_rms"] for n in LEVELS])
    assert (rms>0).all()
    return rms


def combine(data):
    norm={}
    for k in BASE:
        coef=classifier(data,k)
        if k in ("aligned","score","score_matched"):
            norm[k]=coef/normalizers(data,k)[:,None,:]
        yield k,coef
    for k,p in gates(data).items():
        a="score_matched" if k=="scores_adaptive" else "aligned"
        yield k,blend(norm[a],norm["score"],p)


def export(pool):
    path=PRED/f"{pool}_weights.npz"
    report=read(path.with_suffix(".json"))
    assert report["sha256"]==digest(path)
    check(report["sources"])
    mark=PRED/f"{pool}_export.json"
    if mark.exists():
        check(read(mark)["files"])
        return
    index=LEVELS.index(64)*len(SEEDS)
    files=[path,path.with_suffix(".json"),CODE/"compile.py"]
    with np.load(path,allow_pickle=False) as data:
        for k,coef in combine(data):
            assert coef.shape==(4,WIDTH+1,len(LEVELS)*len(SEEDS)) and np.isfinite(coef).all()
            if k not in RELEASE:
                continue
            one=PRED/f"{pool}_{k}_64.npz"
            files.append(one)
            w,b=coef[:,:-1,index],coef[:,-1,index]
            np.savez(one,depth=20,w=w,bias=b)
            if pool=="existing" and k=="aligned":
                with np.load("package/delta20.npz") as reference:
                    assert np.allclose(w,reference["w"],rtol=0,atol=1.e-8)
                    assert np.allclose(b,reference["bias"],rtol=0,atol=1.e-8)
    save(mark,dict(pool=pool,models=list(RELEASE),draw=0,labels=64,files=bind(files)))
    print("Compiled for one pass",pool,flush=True)


if __name__=="__main__":
    check_key()
    for pool in cohorts():
        export(pool)
