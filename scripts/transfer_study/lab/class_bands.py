"""Simultaneous uncertainty on class rates. See CLASSES.md for the scope and timing."""
from pathlib import Path
import numpy as np
import pandas as pd

from confirmation.common import GROUPS, REPORT, PRED, LEVELS, check, read, save, digest, bind
from confirmation.seal import open_sealed, LOCK
from confirmation.grade import strata
from intervals import sample
from metrics_study import open_exam
from lab.bands import simultaneous

SEED=954321
N=20000
TAIL=.005
ARMS=("score","score_matched","teacher_calibrated","gold")
SOURCES=("qqp","paws","redis","macro")


def get(k,pool,split):
    if split=="initial":
        if k=="teacher_calibrated":
            with np.load("grades/context_teacher.npz") as f:
                return f["logits"]
        with np.load(f"out/answers/low/{k}.npz") as f:
            return f["panel"]
    return np.load(PRED/pool/(k+".npy"),allow_pickle=False,mmap_mode="r")


def paired(pool,split,g,y,take):
    # A class mean has weight 1/6 in sample(). Multiplication by six isolates a single cell.
    parts=strata(g,y)
    h=(get("aligned",pool,split)[:,:,take]>0)==y
    result={}
    for k in ARMS:
        right=(get(k,pool,split)[:,:,take]>0)==y
        delta=h.astype("d")-right
        tasks=[]
        keys=[]
        for i,n in enumerate(LEVELS):
            for j,s in enumerate(GROUPS):
                for c,name in enumerate(("no","yes")):
                    mask=(g==j)&(y==c)
                    tasks.append(6*delta[i]*mask)
                    keys.append((k,str(n),s,name))
        # Reuse the same random indices for every method.
        f,x=sample(tasks,parts,reps=N,seed=SEED)
        for j,key in enumerate(keys):
            result[key]=np.stack((f[:,j],x[:,j]))
        for name in ("no","yes"):
            for s in GROUPS:
                result[k,"all",s,name]=np.mean([result[k,str(n),s,name] for n in LEVELS],axis=0)
            for n in (*map(str,LEVELS),"all"):
                result[k,n,"macro",name]=np.mean([result[k,n,s,name] for s in GROUPS],axis=0)
        print("Completed paired sampling",pool,split,k,flush=True)
    assert len(result)==128
    return result


def observations(pool,split,mapping):
    metrics=pd.read_csv(REPORT/"by_class.csv",dtype={"budget":str})
    metrics=metrics[(metrics.pool==pool)&(metrics.split==split)]
    rows=[]
    for k,n,s,c in mapping:
        t=metrics
        if s!="macro":
            t=t[t.source==s]
        if n!="all":
            t=t[t.budget==n]
        v=t.groupby(["method","draw"])[c].mean()
        diff=(v.loc["aligned"]-v.loc[k]).to_numpy()
        assert len(diff)==32
        rows.append(dict(pool=pool,split=split,left="aligned",right=k,budget=n,source=s,
                         outcome=c,difference=diff.mean(),wins=int((diff>0).sum())))
    z=pd.DataFrame(rows)
    comparison=pd.read_csv(REPORT/"class_differences.csv")
    ref=comparison[(comparison.pool==pool)&(comparison.split==split)].set_index(["right","source"])
    for r in z[z.budget=="all"].itertuples():
        assert abs(r.difference-ref.loc[(r.right,r.source),r.outcome])<1.e-9
    return z


def limits(table,matrices):
    info={}
    for name in ("fixed","crossed"):
        draws=matrices[name]
        assert draws.shape==(N,len(table))
        theta=table.difference.to_numpy()
        # Compare the bootstrap center and the independent estimate from the original counts.
        err=np.abs(draws.mean(axis=0)-theta)
        assert np.all(err<=8*draws.std(axis=0)/np.sqrt(N)+1.e-8)
        lo,hi,info[name],mx=simultaneous(draws,theta,tail=TAIL)
        table[name+"_lo"],table[name+"_hi"]=lo,hi
        if name+"_max" in matrices:
            assert np.allclose(mx,matrices[name+"_max"])
        info[name]["max_center_delta"]=float(err.max())
    return info


def run():
    _,g,y=open_sealed()
    old,old_y=open_exam()
    index=old.domain.isin(GROUPS).to_numpy()
    old_g=np.array([GROUPS.index(x) for x in old.domain[index]])
    check(read(REPORT/"bands.json")["files"])
    check(read(REPORT/"class_check.json")["outputs"])
    summary={}
    result=[]
    paths=[]
    for pool,split,a,b,sel in (("existing","initial",old_g,old_y[index],index),
                                    ("existing","fresh",g,y,slice(None)),
                                    ("pool_1","fresh",g,y,slice(None))):
        source=pool+"_"+split
        raw=paired(pool,split,a,b,sel)
        stat=observations(pool,split,raw)
        matrices=dict(zip(("fixed","crossed"),np.stack(list(raw.values()),-1)))
        summary[source]=limits(stat,matrices)
        path=REPORT/("class_samples_"+source+".npz")
        np.savez(path,**matrices)
        paths.append(path)
        stat["column"]=np.arange(len(stat))
        result.append(stat)
    full=pd.concat(result,ignore_index=True)
    bands=pd.read_csv(REPORT/"bands.csv")
    recheck=[]
    for pool in ("existing","pool_1"):
        table=bands[bands.pool==pool].sort_values("column").copy()
        assert table.column.tolist()==list(range(len(table)))
        with np.load(REPORT/(pool+"_sensitivity_draws.npz")) as matrices:
            summary[pool+"_general"]=limits(table,matrices)
        recheck.append(table)
    wide=pd.concat(recheck,ignore_index=True)
    assert len(wide)+len(full)==1098 and len(summary)==5
    for path,frame in (("extended_bands.csv",wide),("class_bands.csv",full)):
        dest=REPORT/path
        frame.to_csv(dest,index=False)
        paths.append(dest)
    save(REPORT/"extended_check.json",dict(post_result=True,groups=summary,method=digest(__file__),
          seed=SEED,draws=N,lock=digest(LOCK),files=bind(paths),contrasts=len(wide)+len(full)))
    print(full[(full.budget=="all")&(full.right=="score")&(full.source.isin(["qqp","macro"]))].round(3)
          .to_string(index=False))
    print("Checked",len(full),"class and",len(wide),"general estimates")


if __name__=="__main__":
    run()
