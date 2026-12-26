"""Deployment-only check of named versus pooled source normalization on identical prompts.

Added before opening confirmation results, after freezing the student heads.
No alternative is eligible to replace a reported model.
"""
import sys
import numpy as np
import pandas as pd

from confirmation.common import (CODE,DATA,CACHE,PRED,REPORT,LEVELS,GROUPS,bind,check,save,read,
                                 domains,digest,check_key,cohorts)
from confirmation.compile import RELEASE


def capture():
    check_key()
    inputs=[CACHE/"held_student.npz",CODE/"usage.py",DATA/"held.json"]
    g=domains(read(inputs[-1]))
    with np.load(inputs[0]) as f:
        x=f["states"].reshape(len(g),-1).astype("d")
    values={}
    tested={}
    for p in cohorts():
        for k in RELEASE:
            head=PRED/f"{p}_{k}_64.npz"
            compare=PRED/p/(k+".npy")
            inputs.extend([head,compare])
            with np.load(head) as z:
                margins=x@z["w"].T+z["bias"]
            name=p+"_"+k
            active=margins[np.arange(len(x)),g]
            normal=np.load(compare,mmap_mode="r")[LEVELS.index(64),0]
            error=float(np.max(abs(active-normal)))
            assert error<1e-8 and np.array_equal(active>0,normal>0)
            tested[name]=error
            values[name]=np.column_stack((active,margins[:,3]))
        # The probability weights sum to one. In the fallback case the two rules coincide.
        assert np.allclose(values[p+"_adaptive"][:,1],values[p+"_third"][:,1],atol=1.e-10,rtol=0.)
    file=CACHE/"pooled.npz"
    np.savez(file,**values)
    save(CACHE/"pooled.meta",dict(files=bind(inputs+[file]),maximum_deltas=tested))
    print("Pooled and source-aware exports",len(values),max(tested.values()),flush=True)


def grade():
    from confirmation.seal import open_sealed
    rows,g,y=open_sealed()
    check(read(CACHE/"pooled.meta")["files"])
    table=[]
    with np.load(CACHE/"pooled.npz") as f:
        for p in cohorts():
            for k in RELEASE:
                pred=f[p+"_"+k]>0
                for j,mode in enumerate(("known","other")):
                    ok=pred[:,j]==y
                    diff=pred[:,0]!=pred[:,1]
                    parts=[100*ok[g==i].mean() for i in range(3)]
                    table.append(dict(pool=p,method=k,domain=mode,
                        **dict(zip(GROUPS,parts)),macro=np.mean(parts),items=100*ok.mean(),
                        correct=ok.sum(),pairs=len(g),changed=diff.sum()))
    d=pd.DataFrame(table)
    ref=pd.read_csv(REPORT/"accuracy.csv",dtype={"budget":str})
    ref=ref[ref.budget=="64"].set_index(["pool","method"])
    for r in d[d.domain=="known"].itertuples():
        assert np.isclose(r.macro,ref.at[(r.pool,r.method),"first_macro"])
    d.to_csv(REPORT/"deployment.csv",index=False)
    print(d.round(3).to_string(index=False))


if __name__=="__main__":
    {"capture":capture,"grade":grade}[sys.argv[1]]()
