"""Post-result family sensitivity. Fixed predictions only. See BANDS.md."""
import numpy as np
import pandas as pd

from confirmation.common import REPORT, GROUPS, LEVELS, SEEDS, cohorts, check, digest, read, save, bind
from confirmation.grade import ALL, REPS, SEED, decision, strata
from confirmation.seal import LOCK, open_sealed
from intervals import sample


def simultaneous(x,theta,tail=.0125):
    """A common critical value for a single pool and one resampling scheme."""
    assert x.shape[1]==len(theta) and np.isfinite(x).all() and np.isfinite(theta).all()
    variation=x.std(0,ddof=1)
    valid=variation>1e-10
    assert valid.any()
    maximum=np.max(np.abs((x[:,valid]-theta[valid])/variation[valid]),axis=1)
    critical=float(np.quantile(maximum,1-tail,method="higher"))
    margin=np.where(valid,variation*critical,np.nan)
    info=dict(critical=critical,constant=int((~valid).sum()),columns=len(variation),tail=tail)
    return theta-margin,theta+margin,info,maximum


def new(pool,g,y):
    """Use common indices for budgets, methods and the three strata pairs."""
    records=[]
    values=[]
    raw=[]
    controls=[k for k in ALL if k!="aligned"]
    acc=pd.read_csv(REPORT/"accuracy.csv",dtype={"budget":str})
    ref=acc[acc.pool==pool].set_index(["method","budget"])
    h=decision(pool,"aligned")==y
    right={k:decision(pool,k)==y for k in controls}
    for a,n in enumerate(LEVELS):
        tasks=[]
        labels=[]
        for k in controls:
            diff=h[a].astype("d")-right[k][a]
            for j,src in enumerate(GROUPS):
                sel=g==j
                z=3*diff*sel
                tasks.append(z)
                labels.append((k,src,str(n),False))
                if n==64:
                    tasks.append(z[:1])
                    labels.append((k,src,"64",True))
                    x=diff[0,sel]
                    raw.append(dict(pool=pool,source=src,right=k,n=len(x),
                                    fixes=(x>0).sum(),losses=(x<0).sum(),net=x.sum()))
        pair=sample(tasks,strata(g,y),reps=REPS,seed=SEED)
        for i,label in enumerate(labels):
            records.append(label)
            values.append(np.stack([b[:,i] for b in pair]))
        print(pool,n,len(tasks),flush=True)
        del tasks
    v=dict(zip(records,values,strict=True))
    for k in controls:
        for src in GROUPS:
            v[k,src,"all",False]=np.mean([v[k,src,str(n),False] for n in LEVELS],axis=0)
        for n,f in [*( (str(t),False) for t in LEVELS ),("64",True),("all",False)]:
            v[k,"macro",n,f]=np.mean([v[k,src,n,f] for src in GROUPS],axis=0)
    rows=[]
    for k,src,n,f in v:
        field=("first_" if f else "")+src
        theta=ref.at[("aligned",n),field]-ref.at[(k,n),field]
        rows.append(dict(pool=pool,left="aligned",right=k,source=src,budget=n,exported=f,
                         difference=theta,origin="sensitivity"))
    assert len(rows)==len(controls)*4*5
    return pd.DataFrame(rows),np.stack(list(v.values()),-1),raw


def augment(pool,g,y):
    extra,samples,counts=new(pool,g,y)
    pre=pd.read_csv(REPORT/"effects.csv",dtype={"budget":str})
    pre=pre[pre.pool==pool].sort_values("number").reset_index(drop=True)
    assert pre.number.to_list()==list(range(77))
    pre["origin"]="initial_grade"
    with np.load(REPORT/(pool+"_draws.npz")) as z:
        saved=np.stack([z["fixed"],z["crossed"]])
    ix={(r.right,r.source,r.budget,r.exported):i for i,r in extra.iterrows()}
    shared=[]
    for j,r in pre.iterrows():
        if "aligned" not in (r.left,r.right):
            continue
        sign=1 if r.left=="aligned" else -1
        key=(r.right if sign==1 else r.left,r.source,r.budget,r.exported)
        if key not in ix:
            continue
        i=ix[key]
        assert abs(r.difference-sign*extra.loc[i,"difference"])<1e-9
        shared.append(np.max(np.abs(saved[:,:,j]-sign*samples[:,:,i])))
    assert len(shared)>=17 and max(shared)<1e-8,shared
    fields=list(extra.columns)
    frame=pd.concat([pre[fields],extra],ignore_index=True)
    draws=np.concatenate([saved,samples],-1)
    info=dict(shared=len(shared),largest_resample_difference=float(max(shared)))
    assert np.isfinite(draws).all()
    matrices={}
    for j,k in enumerate(("fixed","crossed")):
        lo,hi,info[k],mx=simultaneous(draws[j],frame.difference.to_numpy())
        frame[k+"_lo"],frame[k+"_hi"]=lo,hi
        matrices[k+"_max"]=mx
        matrices[k]=draws[j]
    np.savez(REPORT/(pool+"_sensitivity_draws.npz"),**matrices)
    frame["column"]=np.arange(len(frame))
    print(pool,info,flush=True)
    return frame,info,counts


def run():
    rows,g,y=open_sealed()
    proof=read(REPORT/"decisions.json")
    assert proof["lock"]==digest(LOCK) and proof["seed"]==SEED and proof["replicates"]==REPS
    check(proof["outputs"])
    tables=[]
    swaps=[]
    audit={}
    for p in cohorts():
        table,audit[p],raw=augment(p,g,y)
        tables.append(table)
        swaps.extend(raw)
    full=pd.concat(tables,ignore_index=True)
    assert len(full)==714 and len(rows)==34816
    full.to_csv(REPORT/"bands.csv",index=False)
    pd.DataFrame(swaps).to_csv(REPORT/"export_swaps.csv",index=False)
    files=[REPORT/"bands.csv",REPORT/"export_swaps.csv",*REPORT.glob("*_sensitivity_draws.npz")]
    save(REPORT/"bands.json",dict(post_result=True,lock=proof["lock"],families=4,results=audit,
                files=bind(files),contrasts=len(full),script=digest(__file__)))
    print(full[(full.origin=="sensitivity") & (full.source=="macro") & (full.budget=="all") &
               full.right.isin(["score","teacher_calibrated","score_matched","third","gold"])]
          .round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
