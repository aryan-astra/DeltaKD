"""Report all post-projection controls alongside the unmodified, preselected readout."""
from pathlib import Path
import numpy as np
import pandas as pd

from registry import DIR, read, MAIN, OTHER, HEADS, N
from rotate_control import OUT, ROOT, FAMILIES, SEEDS
from metrics_study import open_exam
from restore_study import fingerprint
from student_space import REPEATS, BUDGETS
from intervals import sample


def check():
    index = read(OUT/"index.json")
    assert index["plan"]==fingerprint("SPECTRUM.md")
    assert set(index["records"])=={k+str(s) for k in FAMILIES for s in SEEDS}
    for method,q in index["records"].items():
        assert fingerprint(ROOT/(method+".npz"))==q["sha256"]
        assert fingerprint(OUT/(method+".npz"))==q["scores"]
        with np.load(OUT/(method+".npz")) as f:
            assert f["panel"].shape==(3,32,N) and np.isfinite(f["panel"]).all()
        assert np.isclose(q["dimension"],index["effective_dimension"],atol=1e-8)
        with np.load(ROOT/(method+".npz")) as f:
            pos = 0
            for low, high in index["bands"]:
                length = high-low
                n = length**2
                rotation = f["rotation"][pos:pos+n].reshape(length,length)
                assert np.allclose(rotation.T@rotation,np.eye(length),atol=1e-9)
                pos += n
            assert pos==len(f["rotation"])
    return index


def main():
    rows, y = open_exam()
    index = check()
    dom = rows.domain.to_numpy()
    blocks = [np.where((dom==d) & (y==label))[0] for d in MAIN for label in (False,True)]
    ix = np.concatenate(blocks)
    methods = {"aligned":HEADS/"low/aligned.npz"}
    methods.update({name:OUT/(name+".npz") for name in index["records"]})
    scores = {}
    ledger = []
    for name,path in methods.items():
        with np.load(path) as f:
            a = ((f["panel"]>0)==y[None,None]).astype("d")
        scores[name] = a
        avg = {d:100*a[:,:,dom==d].mean(-1) for d in MAIN+OTHER}
        overall = 100*a[:,:,ix].mean(-1)
        for i,n in enumerate(BUDGETS):
            for j,seed in enumerate(REPEATS):
                ledger.append(dict(name=name, size=n, seed=seed, main=overall[i,j],
                                   **{g:v[i,j] for g,v in avg.items()}))
    for prefix in FAMILIES:
        scores[prefix] = sum(scores[prefix+str(seed)] for seed in SEEDS)/len(SEEDS)
    contrasts = {}
    for name, s in scores.items():
        if name=="aligned":
            continue
        d = scores["aligned"]-s
        contrasts[(name,"all")] = d.mean(0)
        for i,n in enumerate(BUDGETS):
            contrasts[(name,n)] = d[i]
    a,b = sample(list(contrasts.values()),blocks,reps=20000, seed=336003)
    rec = []
    for i, ((name, n), delta) in enumerate(contrasts.items()):
        z = 100*delta[:,ix].mean(1)
        fl,fh = np.quantile(a[:,i],[.025,.975])
        cl,ch = np.quantile(b[:,i],[.025,.975])
        rec.append(dict(control=name,budget=n,difference=z.mean(),fixed_lo=fl,fixed_hi=fh,
                        crossed_lo=cl,crossed_hi=ch,wins=int((z>0).sum()),
                        **{g:100*delta[:,dom==g].mean() for g in MAIN}))
    pd.DataFrame(ledger).to_csv(DIR/"rotations.csv",index=False)
    pd.DataFrame(rec).to_csv(DIR/"rotation_effects.csv",index=False)
    pd.DataFrame(index["records"]).T.to_csv(DIR/"rotation_geometry.csv")
    np.savez(DIR/"rotation_draws.npz", seed=336003, keys=np.array([f"{k}/{n}" for k,n in contrasts]),
             fixed=a,crossed=b)
    print(pd.DataFrame([r for r in rec if r["budget"]=="all"]).round(4).to_string(index=False))


if __name__=="__main__":
    main()
