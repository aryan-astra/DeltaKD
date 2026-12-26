"""Exploratory sensitivity grid over sealed decisions and equal-label reference readouts."""
from itertools import combinations
import json
import numpy as np
import pandas as pd

from figures.context_fit import SIGNAL, ROLES, SIZES
from intervals import sample, B
from metrics_study import open_exam
from registry import DIR, LOCK, MAIN, OTHER, N, read
from restore_study import fingerprint
from student_space import BUDGETS

SEED = 516403
ARMS = ("aligned","hidden_only","partial","score","score_matched","gold","gold20","gold28",
        "gold28orig","self_only","prior","null0","null1","null2")
CONTROL = ("score","score_matched")
ALL = "all"
TARGET = "aligned"


def load(rows,y):
    info = read(DIR/"context_fit.json")
    assert fingerprint(LOCK)==info["lock"]==SIGNAL
    assert all(fingerprint(p)==h for p,h in info["files"].items())
    labels = {}
    with np.load(DIR/"correct.npz") as f:
        for key in ARMS:
            labels[key] = np.stack([np.unpackbits(f[f"low/{key}/{n}"],axis=1,count=N)
                                    for n in BUDGETS]).astype("d")
    labels["null_mean"] = sum(labels["null"+str(i)] for i in range(3))/3.
    new = []
    for role in ROLES:
        with np.load(DIR/("context_"+role+".npz")) as f:
            pred = f["logits"]>0
        assert pred.shape==(*SIZES,N)
        out = (pred==y).astype("d")
        labels[role] = out
        for source in (*MAIN,*OTHER,"main"):
            sel = rows.domain.isin(MAIN).to_numpy() if source=="main" else (rows.domain==source).to_numpy()
            yes,no = sel & y,sel & ~y
            tp = pred[:,:,yes].sum(2)
            tn = (~pred[:,:,no]).sum(2)
            assert np.array_equal(tp+tn,out[:,:,sel].sum(2))
            for b,n in enumerate(BUDGETS):
                for i in range(SIZES[1]):
                    new.append(dict(model=role,source=source,budget=n,draw=i,tp=tp[b,i],tn=tn[b,i],
                        fp=no.sum()-tn[b,i],fn=yes.sum()-tp[b,i],
                        accuracy=100*(tp[b,i]+tn[b,i])/sel.sum(),
                        balanced=50*(tp[b,i]/yes.sum()+tn[b,i]/no.sum())))
    pd.DataFrame(new).to_csv(DIR/"reference_per_fit.csv",index=False)
    return labels


def grid(labels,rows,y):
    origin = rows.origin.to_numpy()
    domain = rows.domain.to_numpy()
    use = np.flatnonzero(np.isin(domain,MAIN))
    test,public = domain[use],origin[use]!="train"
    assert public.sum()==8427
    mask = {k:test==k for k in MAIN}
    mask.update(main=np.ones(len(use),bool),public=public)
    mask.update({"omit_"+k:test!=k for k in MAIN})
    # All eight cells are sampled independently. Fix the two PAWS origins as well as source and
    # class. We compensate for sample()'s equal cell means by weighting observations by cell size.
    cells = [np.flatnonzero((test==k)&(y[use]==t)&(public==p))
             for k in MAIN for t in (False,True) for p in (False,True)]
    cells = [c for c in cells if len(c)]
    assert len(cells)==8 and sum(map(len,cells))==len(use)
    count = np.empty(len(use),"d")
    for cell in cells:
        count[cell] = len(cell)*len(cells)
    trials, meta, details = [], [], {}
    for k,v in labels.items():
        z = v[:,:,use]
        assert z.shape==(3,32,12288)
        details[k] = {str(n):z[j] for j,n in enumerate(BUDGETS)}
        details[k][ALL] = z.mean(0)
    def effect(left,right,budget=ALL,source="main",other_size=None,other_group=None):
        a = details[left][str(budget)]
        b = details[right][str(budget if other_size is None else other_size)]
        ma = mask[source]
        def contribution(v,m):
            return v*m*(count/m.sum())
        matrix = contribution(a-b,ma)
        diff = (a[:,ma]-b[:,ma]).mean(1)
        group = source
        size = str(budget)
        if other_group:
            mb = mask[other_group]
            diff -= (a[:,mb]-b[:,mb]).mean(1)
            matrix -= contribution(a-b,mb)
            group += " minus "+other_group
        if other_size:
            size += " vs "+str(other_size)
        trial = dict(left=left,right=right,budget=size,subset=group,difference=100*diff.mean(),
                     wins=(diff>0).sum(),fit_min=100*diff.min(),fit_max=100*diff.max())
        assert np.isclose(np.mean([matrix[:,c].mean() for c in cells]),diff.mean())
        trials.append(matrix)
        meta.append(trial)

    for n in (*BUDGETS,ALL):
        for k in (*CONTROL,*ROLES):
            effect(TARGET,k,n)
            for src in MAIN:
                effect(TARGET,k,n,src)
            effect(TARGET,k,n,"public")
        for base in ("gold","gold20","gold28","gold28orig","hidden_only","self_only","partial","null_mean"):
            effect(TARGET,base,n)
        for alt in (*CONTROL,"gold","partial"):
            effect("hidden_only",alt,n)
    for k in CONTROL:
        for x,z in combinations(MAIN,2):
            effect(TARGET,k,source=x,other_group=z)
        for x in MAIN:
            effect(TARGET,k,source="omit_"+x)
        for source in ("main",*MAIN):
            z = len(trials)
            effect(TARGET,k,256,source)
            effect(TARGET,k,16,source)
            diff = trials[z]-trials[z+1]
            d = np.mean([diff[:,c].mean(1) for c in cells],axis=0)
            trials[z:] = [diff]
            meta[z:] = [dict(left=TARGET,right=k,budget="256 minus 16",subset=source,
                              difference=100*d.mean(),wins=(d>0).sum(),fit_min=100*d.min(),fit_max=100*d.max())]
    for base in ("gold","gold20","gold28","gold28orig"):
        for src in ("main","public"):
            effect(TARGET,base,64,src,other_size=256)
    tab = pd.DataFrame(meta)
    assert not tab.duplicated(["left","right","budget","subset"]).any()
    values = [dict(model=k,budget=b,subset=subset,accuracy=100*v[:,sel].mean())
              for k,estimates in details.items() for b,v in estimates.items() for subset,sel in mask.items()]
    return trials,cells,tab,pd.DataFrame(values)


def intervals(frame, name, data):
    mean = frame.difference.to_numpy()
    spread = data.std(axis=0,ddof=1)
    assert np.isfinite(data).all() and (spread>0).all()
    maximum = np.max(abs(data-mean)/spread, axis=1)
    critical = np.quantile(maximum,.95)
    a,b = np.quantile(data,[.025,.975],axis=0)
    frame[name+"_lo"],frame[name+"_hi"]=a,b
    frame[name+"_family_lo"],frame[name+"_family_hi"]=mean-critical*spread,mean+critical*spread
    return float(critical)


def run():
    rows,y = open_exam()
    trials,cells,table,absolute = grid(load(rows,y),rows,y)
    fixed,crossed = sample(trials,cells,reps=B,seed=SEED)
    report = dict(family=len(table),cells=list(map(len,cells)),seed=SEED,replicates=B,
                  fixed=intervals(table,"fixed",fixed),crossed=intervals(table,"crossed",crossed),
                  lock=fingerprint(LOCK), fit=fingerprint(DIR/"context_fit.json"),
                  script=fingerprint(__file__))
    check = table.set_index(["left","right","budget","subset"])
    raw = pd.read_csv(DIR/"paired.csv").set_index("comparison")
    for k in (*CONTROL,"gold","hidden_only","partial","self_only"):
        expected=raw.at["aligned - "+k,"difference"]
        assert abs(expected-check.at[(TARGET,k,ALL,"main"),"difference"])<1e-9
    for k in ("gold20","gold28"):
        expected=raw.at["aligned64 - "+k+"_256","difference"]
        assert abs(expected-check.at[(TARGET,k,"64 vs 256","main"),"difference"])<1e-9
    scores = absolute.set_index(["model","budget","subset"])
    for key,r in check.iterrows():
        a,b,n,g=key
        def val(n1,n2,g):
            return scores.at[(a,n1,g),"accuracy"]-scores.at[(b,n2,g),"accuracy"]
        if " minus " in n:
            v = val("256","256",g)-val("16","16",g)
        elif " vs " in n:
            v = val("64","256",g)
        elif " minus " in g:
            u,t = g.split(" minus ")
            v = val(n,n,u)-val(n,n,t)
        else:
            v = val(n,n,g)
        assert abs(r.difference-v)<1e-9
    np.savez(DIR/"context_draws.npz",fixed=fixed,crossed=crossed,keys=check.index.to_frame().to_numpy(str))
    table.to_csv(DIR/"context_effects.csv",index=False)
    absolute.to_csv(DIR/"context_estimates.csv",index=False)
    (DIR/"context_audit.json").write_text(json.dumps(report,indent=2,sort_keys=True))
    print(report)
    print(absolute[absolute.subset=="main"].pivot(index="model",columns="budget",values="accuracy").round(3))
    print(table[(table.left==TARGET)&(table.subset=="main")&(table.budget.isin([ALL,"64","64 vs 256",
            "256 minus 16"]))][["right","budget","difference","wins","crossed_lo","crossed_hi",
                                "crossed_family_lo","crossed_family_hi"]].round(3).to_string(index=False))


if __name__=="__main__":
    run()
