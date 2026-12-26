"""Paired mean-latency ratios and observed hardware costs for each two-model contest."""
import json
import numpy as np
import pandas as pd

from registry import DIR, read
from restore_study import fingerprint

SEED = 748963
REPS = 20000


def interval(a,b,rng):
    # Resample paired rounds and length strata independently, applying both to each model.
    r,c = a.shape
    assert a.shape==b.shape==(6,24)
    u = rng.multinomial(r,np.full(r,1/r),size=REPS)/r
    v = rng.multinomial(c,np.full(c,1/c),size=REPS)/c
    ta,tb = [((u@x)*v).sum(1) for x in (a,b)]
    return np.column_stack((ta,tb,tb/ta,1-ta/tb))


def run():
    output=[]
    rng = np.random.default_rng(SEED)
    resamples = {}
    facts = {}
    for tag in ("teacher","large","nli"):
        file = DIR/("speed_"+tag)
        meta = read(file.with_suffix(".json"))
        assert all(fingerprint(file.with_suffix(k))==h for k,h in meta["hash"].items())
        assert meta["cohort"]==fingerprint("run/dev.json")
        h=meta["script"]
        assert h==fingerprint("figures/reference_speed.py")
        facts[tag]=fingerprint(file.with_suffix(".json"))
        t = pd.read_csv(file.with_suffix(".csv"))
        assert len(t)==576 and (t.ms>0).all()
        for size in (1,32):
            d = t[t.batch==size]
            arr = []
            row = dict(reference=tag,batch=size)
            for k,col,mul in [("delta20","student",1),(tag,"reference",2)]:
                a = d[d["head"]==k]
                assert (a.prompts==size*mul).all()
                v = a.pivot(index="round",columns="stratum",values="ms").to_numpy()
                assert np.isfinite(v).all() and len(a)==144
                arr.append(v)
                info = meta["runs"][k+"_"+str(size)]
                assert np.isclose(info["ms"],v.mean()) and info["correlation"]>.97
                row.update({col+"_ms":v.mean(),col+"_median":np.median(v),
                    col+"_p95":np.quantile(v,.95),col+"_pairs_s":1000*size/v.mean(),
                    col+"_weight_mib":meta["weights"][k]/2**20,col+"_extra_mib":a.extra_mib.max(),
                    col+"_tokens_pair":a.tokens.mean()/size,col+"_first_share":(a.position==0).mean(),
                    col+"_decision_drift":info["disagree"]})
            a,b=arr
            samples = interval(a,b,rng)
            resamples[tag+"_"+str(size)]=samples
            row["reference_over_student"]=b.mean()/a.mean()
            row["student_saving"]=1-a.mean()/b.mean()
            for j,col in enumerate(("student_ms","reference_ms","reference_over_student","student_saving")):
                row[col+"_lo"],row[col+"_hi"]=np.quantile(samples[:,j],[.025,.975])
            output.append(row)
    ledger=pd.DataFrame(output)
    ledger.to_csv(DIR/"time_comparison.csv",index=False)
    np.savez(DIR/"time_draws.npz",**resamples,seed=SEED,reps=REPS)
    info={"runs":facts,"script":fingerprint(__file__),"seed":SEED,"replicates":REPS}
    (DIR/"time_audit.json").write_text(json.dumps(info,indent=2))
    print(ledger[["reference","batch","student_ms","reference_ms","reference_over_student",
        "reference_over_student_lo","reference_over_student_hi","student_saving","student_weight_mib",
        "reference_weight_mib","student_decision_drift","reference_decision_drift"]].round(4).to_string(index=False))


if __name__=="__main__":
    run()
