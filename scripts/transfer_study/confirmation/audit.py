"""Independent verification of examples, deployment agreement, outcomes and interval decisions."""
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from components import exposures,key
from sample import FIELDS
from tables_study import HERE
from confirmation.common import (PRED, CACHE, DATA, REPORT, SEEDS, LEVELS, GROUPS, cohorts, digest, read,
                                 check, save, bind)
from confirmation.seal import LOCK, open_sealed
from confirmation.score import ALL


def cases(rows,y):
    root=read(DATA/"selection.json")
    previous=read("blind/cases.json")
    seen={a["group"] for a in previous}
    blocked=exposures()|{key(t[k]) for t in previous for k in ("a","b")}
    train=read(DATA/"pool_1.json")
    assignments={k:{} for k in GROUPS}
    total=Counter()
    for side,items,values in (("fit",train,[r["y"] for r in train]),("hold",rows,y)):
        for r,truth in zip(items,values,strict=True):
            assert r["origin"]=="train" and r["group"] not in seen
            seen.add(r["group"])
            first,second=key(r["a"]),key(r["b"])
            assert first!=second and first not in blocked and second not in blocked
            blocked.update((first,second))
            domain,id_=r["domain"],r["idx"]
            total[domain,side,int(truth)]+=1
            assert id_ not in assignments[domain]
            assignments[domain][id_]=(r["a"],r["b"],int(truth),r["group"])
    indexed={}
    for domain in GROUPS:
        assert all(total[domain,"fit",v]==768 and total[domain,"hold",v]==root["per_class"][domain]
                   for v in (0,1))
        path=HERE/(domain+"-train")
        assert digest(path)==read("blind/releases.json")[path.name]["sha256"]
        a,b=FIELDS[domain]
        pick=assignments[domain]
        check_rows={}
        offset=0
        for part in pq.ParquetFile(path).iter_batches(batch_size=16384,columns=[a,b,"label"]):
            which=sorted(i for i in pick if offset<=i<offset+part.num_rows)
            if which:
                local=part.take(np.array(which)-offset).to_pydict()
                for j,k in enumerate(which):
                    got=(" ".join(local[a][j].split())," ".join(local[b][j].split()),int(local["label"][j]))
                    assert got==pick[k][:3]
                    check_rows[k]=got
            offset+=part.num_rows
        assert set(check_rows)==set(pick)
        indexed[domain]=len(check_rows)
    count=0
    with Path("main_candidates.jsonl").open() as file:
        for line in file:
            g,i,a,b,t,split,ident=json.loads(line)
            if split=="train" and i in assignments[g]:
                assert (a,b,t,ident)==assignments[g][i]
                count+=1
    assert count==len(rows)+len(train)
    return dict(selected=count,by_source=indexed,held=len(rows),training=len(train),component_reuse=0,
               normalized_text_reuse=0)


def reliability(pool):
    if pool=="existing":
        items=read("run/train.json")
        path=Path("run/train_teacher.npz")
    else:
        items=read(DATA/(pool+".json"))
        path=CACHE/(pool+"_teacher.npz")
    g=np.array([GROUPS.index(r["domain"]) for r in items])
    t=np.array([r["y"] for r in items],dtype=bool)
    with np.load(path) as f:
        a=f["logits"].astype("d")
    contrast=a[:,0,1]-a[:,0,0]-a[:,1,1]+a[:,1,0]
    center=np.array([contrast[g==j].mean() for j in range(3)])
    ok=((contrast-center[g])>0)==t
    with np.load(PRED/f"{pool}_weights.npz") as f:
        order=f["order"]
        assert np.array_equal(np.sort(order,axis=1),np.broadcast_to(np.arange(len(t)),order.shape))
        for n in LEVELS:
            ix=order[:,:3*n]
            num=np.stack([((g[ix]==j)&ok[ix]).sum(-1) for j in range(3)],axis=1)
            assert np.array_equal(num,f[f"ok_{n}"])
            assert all(np.all(((g[ix]==j)&(t[ix]==k)).sum(-1)==n//2) for k in (0,1) for j in range(3))
    return len(order)*len(LEVELS)


def validate(pool,g,y,flag):
    eligible=~flag
    strata=[np.flatnonzero((g==j)&(y==k)&eligible) for j in range(3) for k in (False,True)]
    assert all(len(t)>0 for t in strata)
    main=pd.read_csv(REPORT/"per_source.csv")
    main=main[main.pool==pool].set_index(["method","budget","source","draw"]).sort_index()
    stats=pd.read_csv(REPORT/"accuracy.csv",dtype={"budget":str})
    stats=stats[stats.pool==pool].set_index(["method","budget"])
    new={}
    scored=0
    for k in ALL:
        x=np.load(PRED/pool/(k+".npy"),mmap_mode="r",allow_pickle=False)
        truth=(x>0)==y
        scored+=int(truth.size)
        acc=[]
        for j,source in enumerate(GROUPS):
            w=np.flatnonzero(g==j)
            acc.append(100*truth[:,:,w].mean(2))
            code=(x[:,:,w]>0)+2*y[w].astype(int)
            for a,n in enumerate(LEVELS):
                entry=main.loc[(k,n,source)]
                assert np.array_equal(entry.index.to_numpy(),np.arange(len(SEEDS)))
                for v,col in enumerate(("tn","fp","fn","tp")):
                    assert np.array_equal(entry[col],np.count_nonzero(code[a]==v,axis=1))
        for a,n in enumerate(LEVELS):
            val=stats.loc[(k,str(n))]
            assert abs(val.macro-np.mean(acc,axis=0)[a].mean())<1e-9
            assert abs(val["items"]-100*truth[a].mean())<1e-9
            assert abs(val.first_macro-np.mean(acc,axis=0)[a,0])<1e-9
        new[k]=np.stack([100*np.take(truth,index,axis=2).mean((0,2)) for index in strata])
    values=[dict(pool=pool,method=k,accuracy=z.mean(),**{src:z[2*i:2*i+2].mean()
            for i,src in enumerate(GROUPS)}) for k,z in new.items()]
    return new,values,scored,[len(v) for v in strata]


def compare(pool,new):
    df=pd.read_csv(REPORT/"effects.csv",dtype={"budget":str})
    trials=df[df.pool==pool].set_index("number").sort_index()
    d=pd.read_csv(REPORT/"differences.csv")
    d=d[d.pool==pool].set_index("number").sort_index()
    with np.load(REPORT/(pool+"_draws.npz")) as z:
        for kind in ("fixed","crossed"):
            raw=z[kind]
            assert raw.shape==(20000,len(trials))
            qu=np.quantile(raw,[.0125,.025,.975,.9875],axis=0)
            keys=[kind+t for t in ("_adj_lo","_lo","_hi","_adj_hi")]
            assert np.allclose(qu.T,trials[keys],atol=1e-10,rtol=0.)
    retained=[]
    for i,r in trials.iterrows():
        assert abs(np.mean(np.atleast_1d(d.loc[i].difference))-r.difference)<1.e-9
        if r.question=="diagnostic":
            continue
        expected=min(r.fixed_adj_lo,r.crossed_adj_lo)>0
        assert expected==r.passed
        diff=new[r.left]-new[r.right]
        if r.source!="macro":
            j=GROUPS.index(r.source)
            diff=diff[2*j:2*j+2]
        retained.append(dict(pool=pool,question=r.question,left=r.left,right=r.right,source=r.source,
                         original=r.difference,filtered=diff.mean(),shift=diff.mean()-r.difference))
    return retained,len(trials)


def run():
    rows,g,y=open_sealed()
    index=read(REPORT/"decisions.json")
    assert index["lock"]==digest(LOCK)
    check(index["outputs"])
    report={"lock":digest(LOCK),"script":digest(__file__),"rows":cases(rows,y),"pools":{}}
    flag=np.load(CACHE/"sensitivity.npz")["flag"]
    assert len(flag)==len(y) and flag.sum()==read(CACHE/"sensitivity_check.meta")["matched"]
    filtered,metrics=[],[]
    for pool in cohorts():
        chosen=reliability(pool)
        new,values,total,kept=validate(pool,g,y,flag)
        report["pools"][pool]=dict(label_draws=chosen,predictions=total,retained=kept)
        metrics+=values
        table,n=compare(pool,new)
        report["pools"][pool]["contrasts"]=n
        filtered+=table
        print("Audited",pool,report["pools"][pool],flush=True)
    pd.DataFrame(filtered).to_csv(REPORT/"similarity_effects.csv",index=False)
    pd.DataFrame(metrics).to_csv(REPORT/"similarity_accuracy.csv",index=False)
    report["flagged"]=int(flag.sum())
    report["predictions"]=sum(r["predictions"] for r in report["pools"].values())
    save(REPORT/"audit.json",report)
    print("Confirmed",report["rows"],report["predictions"],"decisions",flush=True)


if __name__=="__main__":
    run()
