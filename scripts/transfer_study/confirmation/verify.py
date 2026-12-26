"""NumPy-only independent reanalysis. Inputs are packed correctness bits without source text."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 417219
TESTS = ("aligned","score","score_matched","third","half","scores_adaptive")


def terms(data,source):
    """Four directional source checks and six policy checks. Use independent column indexing."""
    effect={}
    q=source==0
    r=source==2
    for k in ("score","score_matched"):
        effect["aligned",k,"qqp"]=(data["aligned"]-data[k])*(3*q)
        effect[k,"aligned","redis"]=(data[k]-data["aligned"])*(3*r)
    for k in TESTS:
        effect["adaptive",k,"macro"]=data["adaptive"]-data[k]
    return effect


def sample(mat,parts,reps):
    # Each row of mat is a held-out example, columns are contrast-by-fit.
    # Multinomial probabilities give equal weight within a fixed source and label.
    gen=np.random.default_rng(SEED)
    nr=32
    f,c=(np.zeros((reps,10)) for _ in range(2))
    probs=[np.full(n,1/n) for n in parts]
    p=np.full(nr,1/nr)
    for i in range(0,reps,128):
        j=min(i+128,reps)
        count=j-i
        weights=np.concatenate([gen.multinomial(n,v,size=count)/n for v,n in zip(probs,parts)],axis=1)
        est=(weights@mat).reshape(count,10,nr)*(100/6)
        f[i:j]=est.mean(2)
        c[i:j]=(gen.multinomial(nr,p,size=count)[:,None,:]*est).sum(2)/nr
    return f,c


def run(reps=20000):
    started=time.monotonic()
    info=json.loads((ROOT/"spec.json").read_text())
    archive=ROOT/"bits.npz"
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest==info["bits"]
    size=info["cells"]
    parts=np.split(np.arange(sum(size)),np.cumsum(size)[:-1])
    source=np.repeat(np.arange(3),np.reshape(size,(3,2)).sum(1))
    record=[]
    bins={}
    for pool in ("existing","pool_1"):
        with np.load(archive,allow_pickle=False) as f:
            ok={k:np.unpackbits(f[pool+"_"+k],axis=2,count=len(source)).mean(0)
                for k in ("adaptive",*TESTS)}
        assert all(r.shape==(32,len(source)) for r in ok.values())
        differences=terms(ok,source)
        mat=np.vstack(list(differences.values())).T.copy()
        fixed,crossed=sample(mat,size,reps)
        bins[pool+"_fixed"]=fixed
        bins[pool+"_crossed"]=crossed
        for j,((a,b,g),d) in enumerate(differences.items()):
            key="|".join((pool,a,b,g))
            expected=info["expected"][key]
            point=100*np.mean([d[:,ix].mean() for ix in parts])
            assert abs(point-expected["difference"])<1e-9
            lo,hi=np.quantile(fixed[:,j],[.0125,.9875])
            low,high=np.quantile(crossed[:,j],[.0125,.9875])
            end=np.array([lo,hi,low,high])
            delta=float(abs(end-np.array(expected["limits"])).max())
            verdict=bool(min(lo,low)>0.)
            record.append(dict(pool=pool,left=a,right=b,source=g,difference=point,passed=verdict,
                fixed_lo=lo,fixed_hi=hi,crossed_lo=low,crossed_hi=high,
                matches=verdict==expected["passed"],max_endpoint_error=delta))
            print(key,round(point,4),round(low,4),round(high,4),verdict,flush=True)
    with (ROOT/"validation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(record[0]))
        w.writeheader()
        w.writerows(record)
    np.savez(ROOT/"independent_draws.npz",**bins)
    verification=dict(reps=reps,seed=SEED,seconds=time.monotonic()-started,contrasts=len(record),
        all_point_estimates_match=True,all_pass_decisions_match=all(r["matches"] for r in record),
        max_interval_discrepancy=max(r["max_endpoint_error"] for r in record))
    (ROOT/"verification.json").write_text(json.dumps(verification,indent=2))
    print(verification,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reps",type=int,default=20000)
    run(p.parse_args().reps)
