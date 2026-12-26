"""Grade each training pool separately. Resample the six strata, never the raw domain mix."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from confirmation.common import (FOLDER, PRED, REPORT, GROUPS, SEEDS, LEVELS, cohorts,
                                 read, save, digest, bind, check)
from confirmation.score import ALL
from confirmation.seal import LOCK, open_sealed
from intervals import sample

REPS=20000
SEED=472024
PRIMARY=("aligned","score","score_matched","third","half","scores_adaptive")
OTHERS=("lookup","cycle1","cycle2","hard","gold","teacher","teacher_calibrated","hidden_only")
SUBSETS=("qqp","paws","redis","macro","items")


def decision(pool,name):
    return np.load(PRED/pool/(name+".npy"),mmap_mode="r",allow_pickle=False)>0


def strata(groups,y):
    parts=[np.flatnonzero((groups==j)&(y==c)) for j in range(3) for c in (False,True)]
    assert len(set(np.concatenate(parts)))==len(groups)
    assert all(len(a)==len(b) for a,b in zip(parts[::2],parts[1::2]))
    return parts


def outcomes(pool,g,y):
    """All pair counts are per model and draw. The macro average gives every source equal weight."""
    ok={}
    stats=[]
    summary=[]
    measures=[]
    for k in ALL:
        pred=decision(pool,k)
        ok[k]=(pred==y)
        parts={}
        for j,name in enumerate(GROUPS):
            sel=g==j
            tp=pred[...,sel & y].sum(-1)
            tn=(~pred[...,sel & ~y]).sum(-1)
            fp,fn=(sel & ~y).sum()-tn,(sel & y).sum()-tp
            acc=100*(tp+tn)/sel.sum()
            assert np.allclose(acc,100*ok[k][...,sel].mean(-1))
            parts[name]=acc
            for a,b in enumerate(LEVELS):
                for i in range(len(SEEDS)):
                    stats.append(dict(pool=pool,method=k,source=name,budget=b,draw=i,
                        tp=tp[a,i],tn=tn[a,i],fp=fp[a,i],fn=fn[a,i],accuracy=acc[a,i]))
        parts["macro"]=np.mean(list(parts.values()),axis=0)
        parts["items"]=100*ok[k].mean(-1)
        for position,n in enumerate((*LEVELS,"all")):
            def values(t):
                return t.mean(0) if n=="all" else t[position]
            row=dict(pool=pool,method=k,budget=n)
            details=[dict(pool=pool,method=k,budget=n,draw=i) for i in range(len(SEEDS))]
            for q,vec in parts.items():
                a=values(vec)
                row[q]=float(a.mean())
                row["first_"+q]=float(a[0])
                for i,v in enumerate(a):
                    details[i][q]=v
            row["macro_sd"]=values(parts["macro"]).std(ddof=1)
            summary.append(row)
            measures.extend(details)
    return ok,stats,summary,measures


def plan(ok,g,y):
    """Each entry yields a signed difference matrix, one row per paired fit or one export."""
    jobs=[]
    names=[]
    def compare(left,right,source="macro",level="all",question="diagnostic",first=False):
        def select(k):
            array=ok[k]
            if level=="all":
                return array.mean(0)
            n=(64 if k==left else 256) if level=="64 vs 256" else int(level)
            return array[LEVELS.index(n)].astype("d")
        x=select(left)-select(right)
        if first:
            x=x[:1]
        if source in GROUPS:
            x*=3*(g==GROUPS.index(source))
        elif source=="qqp minus redis":
            x*=3*((g==0).astype(int)-(g==2))
        else:
            assert source=="macro"
        jobs.append(x)
        names.append(dict(question=question,left=left,right=right,source=source,
                          budget=str(level),exported=first))

    for comparator in ("score","score_matched"):
        compare("aligned",comparator,source="qqp",question="dependence")
        compare(comparator,"aligned",source="redis",question="dependence")
        for group in ("paws","macro","qqp minus redis"):
            compare("aligned",comparator,source=group)
    for k in PRIMARY:
        compare("adaptive",k,question="improvement")
    for k in OTHERS:
        compare("adaptive",k)
    for k in ("aligned","score","score_matched"):
        for source in GROUPS:
            compare("adaptive",k,source=source)
    for n in LEVELS:
        for k in ("aligned","score","score_matched","third","scores_adaptive","gold","lookup",
                  "teacher_calibrated","teacher"):
            compare("adaptive",k,level=n)
        for src in GROUPS:
            compare("aligned","score",level=n,source=src)
    compare("adaptive","gold",level="64 vs 256")
    compare("aligned","gold",level="64 vs 256")
    for k in ("aligned","score","teacher","teacher_calibrated","third","gold"):
        compare("adaptive",k,level=64,first=True)
    assert not pd.DataFrame(names).duplicated().any()
    return names,jobs


def paired(pool,ok,g,y,reps):
    blocks=strata(g,y)
    names,contrasts=plan(ok,g,y)
    fixed,crossed=sample(contrasts,blocks,reps=reps,seed=SEED)
    assert np.isfinite(fixed).all() and np.isfinite(crossed).all()
    table=[]
    per=[]
    for i,(label,mat) in enumerate(zip(names,contrasts,strict=True)):
        point=100*np.mean([mat[:,part].mean(1) for part in blocks],axis=0)
        f1,f2,f3,f4=np.quantile(fixed[:,i],[.0125,.025,.975,.9875])
        c1,c2,c3,c4=np.quantile(crossed[:,i],[.0125,.025,.975,.9875])
        required=label["question"]!="diagnostic"
        table.append(dict(pool=pool,number=i,**label,difference=point.mean(),wins=(point>0).sum(),
                    draws=len(point),minimum=point.min(),maximum=point.max(),fixed_lo=f2,fixed_hi=f3,
                    crossed_lo=c2,crossed_hi=c3,fixed_adj_lo=f1,fixed_adj_hi=f4,
                    crossed_adj_lo=c1,crossed_adj_hi=c4,passed=bool(min(f1,c1)>0) if required else None))
        for j,v in enumerate(point):
            per.append(dict(pool=pool,number=i,draw=j,difference=v))
    return table,per,fixed,crossed


def gates_by_fit(pool):
    take=[]
    with np.load(PRED/f"{pool}_weights.npz") as f:
        for n in LEVELS:
            q,c=f[f"q_{n}"],f[f"ok_{n}"]
            assert np.allclose(q.sum(1),1.)
            for j,seed in enumerate(f["seeds"]):
                for k,g in enumerate(GROUPS):
                    take.append(dict(pool=pool,budget=n,draw=j,seed=seed,source=g,weight=q[j,k],
                                     teacher_correct=c[j,k],teacher_accuracy=100*c[j,k]/n))
    return take


def crosscheck(measures,table):
    values=measures.set_index(["method","budget","draw"])
    m=values.reset_index()
    m["budget"]=m.budget.astype(str)
    values=m.set_index(["method","budget","draw"]).sort_index()
    for row in table:
        def metric(k):
            target=row["budget"]
            if target=="64 vs 256":
                target="64" if k==row["left"] else "256"
            entries=values.loc[(k,target)]
            field=row["source"]
            if field=="qqp minus redis":
                out=entries.qqp-entries.redis
            else:
                out=entries[field]
            return out.to_numpy()[:row["draws"]]
        diff=metric(row["left"])-metric(row["right"])
        assert np.isclose(diff.mean(),row["difference"],rtol=0,atol=1e-9)
        assert np.isclose(diff.min(),row["minimum"],rtol=0,atol=1e-9)
        assert np.isclose(diff.max(),row["maximum"],rtol=0,atol=1e-9)


def run():
    rows,g,y=open_sealed()
    raw,fit,aggregate,estimates,deltas,weights=[],[],[],[],[],[]
    info=dict(lock=digest(LOCK),n=len(rows),replicates=REPS,seed=SEED,cell_sizes=list(map(len,strata(g,y))),
              pools={},script=digest(__file__))
    for pool in cohorts():
        ok,by_task,summary,details=outcomes(pool,g,y)
        print("Computed frozen scores",pool,flush=True)
        table,diffs,fixed,crossed=paired(pool,ok,g,y,REPS)
        crosscheck(pd.DataFrame(details),table)
        masks={}
        for q in ("dependence","improvement"):
            cond=[r for r in table if r["question"]==q]
            masks[q]=all(r["passed"] for r in cond)
            assert len(cond)=={"dependence":4,"improvement":6}[q]
        info["pools"][pool]=masks
        raw+=by_task
        fit+=details
        aggregate+=summary
        estimates+=table
        deltas+=diffs
        weights+=gates_by_fit(pool)
        np.savez(REPORT/(pool+"_draws.npz"),fixed=fixed,crossed=crossed)
        print("Checked",pool,masks,flush=True)
    for question in ("dependence","improvement"):
        info[question]=all(d[question] for d in info["pools"].values())
    for tag,data in [("per_source",raw),("per_fit",fit),("accuracy",aggregate),
                     ("effects",estimates),("differences",deltas),("weights",weights)]:
        pd.DataFrame(data).to_csv(REPORT/(tag+".csv"),index=False)
    display=pd.DataFrame(estimates)
    primary=display[display.question!="diagnostic"]
    primary.to_csv(REPORT/"planned.csv",index=False)
    print(primary[["pool","left","right","source","difference","wins","crossed_adj_lo",
                   "crossed_adj_hi","passed"]].round(4).to_string(index=False),flush=True)
    info["outputs"]=bind([*REPORT.glob("*.npz"),*REPORT.glob("*.csv")])
    save(REPORT/"decisions.json",info)


if __name__=="__main__":
    run()
