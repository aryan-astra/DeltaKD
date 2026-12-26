"""Count joint right/wrong outcomes for one or multiple fits versus the teacher baselines."""
import numpy as np
import pandas as pd

from registry import MAIN, OTHER, DIR, N
from metrics_study import open_exam
from intervals import sample

STUDENTS = ("low/aligned/64","low/aligned/256","low/score/64","low/self_only/64",
            "low/large_aligned/64","live/delta20","live/ordered25","adapter/features/direct")
REFERENCES = ("ref/student_raw","ref/student","ref/teacher_one","ref/teacher","ref/teacher_calibrated",
              "ref/large_one","ref/large","ref/large_calibrated","ref/nli")


def run():
    rows, y = open_exam()
    dom = rows.domain.to_numpy()
    with np.load(DIR/"correct.npz") as z:
        pred = {k:np.unpackbits(z[k],axis=1,count=N).astype(bool) for k in (*STUDENTS,*REFERENCES)}
    summary = []
    simulations = {}
    paired = [(s,t) for s in STUDENTS for t in REFERENCES]
    controls = [(a,b) for a,b in paired if a in ("low/aligned/64","live/delta20","live/ordered25")
                and b in ("ref/teacher_one","ref/teacher","ref/large","ref/teacher_calibrated","ref/nli")]
    for g in ("main",*MAIN,*OTHER):
        ix = np.flatnonzero(np.isin(dom,MAIN) if g=="main" else dom==g)
        limits = {}
        if g in ("main",*MAIN):
            blocks = [np.flatnonzero((dom[ix]==d)&(y[ix]==label))
                      for d in (MAIN if g=="main" else [g]) for label in (False,True)]
            deltas = [pred[a][:,ix].astype("d")-pred[b][:,ix] for a,b in controls]
            fixed, crossed = sample(deltas,blocks,reps=20000,seed=420543)
            simulations[g+"_fixed"] = fixed
            simulations[g+"_crossed"] = crossed
            for j, pair in enumerate(controls):
                lo, hi = np.quantile(fixed[:,j],[.025,.975])
                l,h = np.quantile(crossed[:,j],[.025,.975])
                limits[pair] = dict(fixed_lo=lo,fixed_hi=hi,crossed_lo=l,crossed_hi=h)
        for s,t in paired:
            a,b = pred[s][:,ix],pred[t][:,ix]
            freq = lambda q: float(q.sum(-1).mean())
            saved, lost = freq(a & ~b),freq(~a & b)
            good, bad = freq(a & b),freq(~a & ~b)
            assert np.isclose(good+bad+saved+lost,len(ix))
            assert np.isclose((saved-lost)/len(ix), a.mean()-b.mean())
            summary.append(dict(dataset=g, student=s, reference=t, pairs=len(ix), fits=len(a),
                                student_accuracy=100*a.mean(), reference_accuracy=100*b.mean(),
                                difference=100*(a.mean()-b.mean()), both_right=good, both_wrong=bad,
                                student_only=saved, reference_only=lost, **limits.get((s,t),{})))
    np.savez(DIR/"teacher_draws.npz", **simulations, comparisons=np.array(controls),seed=420543)
    result = pd.DataFrame(summary)
    result.to_csv(DIR/"teacher_comparison.csv", index=False)
    print(result[(result.student=="low/aligned/64") & (result.reference=="ref/teacher")].round(3).to_string(index=False))


if __name__=="__main__":
    run()
