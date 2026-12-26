"""Diagnose split changes from saved decisions. Never refit thresholds or select models."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from confirmation.common import REPORT, PRED, GROUPS, LEVELS, SEEDS, cohorts, check, digest, read, save, bind
from confirmation.seal import LOCK, open_sealed
from metrics_study import open_exam


def table(pool,split,method,x,g,y):
    assert x.shape==(3,32,len(y)) and np.isfinite(x).all()
    out=[]
    for j,name in enumerate(GROUPS):
        choose=g==j
        z=x[:,:,choose]
        true=y[choose]
        n=int(true.sum())
        assert n>0 and n*2==len(true)
        yes=(z[:,:,true]>0).mean(2)
        no=(z[:,:,~true]<=0).mean(2)
        rk=rankdata(z,axis=-1,method="average")
        auc=(rk[:,:,true].sum(2)-n*(n+1)/2)/(n*n)
        assert np.allclose((yes+no)/2,((z>0)==true).mean(2))
        for i,b in enumerate(LEVELS):
            for s in range(len(SEEDS)):
                out.append(dict(pool=pool,split=split,method=method,source=name,budget=b,draw=s,
                    n_pos=n,n_neg=n,yes=100*yes[i,s],no=100*no[i,s],auc=100*auc[i,s],
                    accuracy=50*(yes[i,s]+no[i,s])))
    return out


def compare(summary):
    rows=[]
    for key,t in summary.groupby(["pool","split","source"]):
        values=t.set_index("method")[["yes","no","auc","accuracy"]]
        for name in values.index:
            if name=="aligned":
                continue
            a,b,c,d=(values.loc["aligned"]-values.loc[name]).tolist()
            assert abs((a+b)/2-d)<1.e-9
            state="mixed"
            if min(a,b)>0:
                state="both_higher"
            elif max(a,b)<0:
                state="both_lower"
            w=-b/(a-b) if a*b<0 else None
            if w is not None:
                assert 0<w<1 and abs(w*a+(1-w)*b)<1.e-9
            rows.append(dict(zip(("pool","split","source"),key),right=name,yes=a,no=b,
                             auc=c,accuracy=d,pattern=state,equal_cost_break_even_prevalence=w))
    return pd.DataFrame(rows)


def run():
    rows,g,y=open_sealed()
    old,truth=open_exam()
    orig=np.array([GROUPS.index(s) if s in GROUPS else -1 for s in old.domain])
    proof=read(REPORT/"decisions.json")
    assert proof["lock"]==digest(LOCK)
    check(proof["outputs"])
    baseline=pd.read_csv("grades/metrics.csv").set_index(["model","subset"])
    fresh=pd.read_csv(REPORT/"per_source.csv")
    names=("aligned","score","score_matched","teacher_calibrated","gold")
    entries=[]
    for k in names:
        if k=="teacher_calibrated":
            with np.load("grades/context_teacher.npz") as f:
                z=f["logits"]
        else:
            with np.load(f"out/answers/low/{k}.npz") as f:
                z=f["panel"]
        entries+=table("existing","initial",k,z,orig,truth)
        for p in cohorts():
            values=np.load(PRED/p/(k+".npy"),mmap_mode="r",allow_pickle=False)
            entries+=table(p,"fresh",k,values,g,y)
    data=pd.DataFrame(entries)
    key=["pool","method","source","budget","draw"]
    a=data[data.split=="fresh"].set_index(key).sort_index()
    b=fresh[fresh.method.isin(names)].set_index(key).sort_index()
    assert a.index.equals(b.index)
    assert np.allclose(a.accuracy,b.accuracy,rtol=0,atol=1e-9)
    assert np.allclose(a.yes,b.tp/a.n_pos*100) and np.allclose(a.no,b.tn/a.n_neg*100)
    first=data[(data.split=="initial")&(data.method!="teacher_calibrated")]
    for (k,s,n),block in first.groupby(["method","source","budget"]):
        ref=baseline.loc[(f"low/{k}/{n}",s)]
        assert np.allclose(block[["accuracy","yes","no","auc"]].mean(),
            100*ref[["accuracy","yes_recall","no_recall","auc"]].astype(float),rtol=0,atol=1e-9)
    fields=["accuracy","yes","no","auc"]
    means=data.groupby(["pool","split","method","source"])[fields].mean().reset_index()
    macro=means.groupby(["pool","split","method"])[fields].mean().reset_index()
    macro["source"]="macro"
    summary=pd.concat([means,macro],ignore_index=True)
    delta=compare(summary)
    assert len(delta)==48 and len(data)==4320
    ref=pd.read_csv(REPORT/"accuracy.csv",dtype={"budget":str})
    ref=ref[(ref.budget=="all") & ref.method.isin(names)].set_index(["pool","method"])
    for r in summary[summary.split=="fresh"].itertuples():
        assert abs(ref.at[(r.pool,r.method),r.source]-r.accuracy)<1e-9
    files=[]
    for tag,d in (("by_class",data),("class_average",summary),("class_differences",delta)):
        path=REPORT/(tag+".csv")
        d.to_csv(path,index=False)
        files.append(path)
    tag=dict(script=digest(__file__),outputs=bind(files),first=digest("blind/predictions.json"),
             second=digest(LOCK),post_result=True,individual_rows=len(data),means=len(summary))
    save(REPORT/"class_check.json",tag)
    print(delta[delta.right.isin(["score","teacher_calibrated"])].round(3).to_string(index=False))
    print("Verified separate splits with",len(data),"individual metric records",flush=True)


if __name__=="__main__":
    run()
