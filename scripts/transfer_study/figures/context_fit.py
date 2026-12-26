"""Recalibrate cached reference scores using exactly the same training rows as each student."""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from registry import DIR, LOCK, N, HEADS, MAIN, read
from restore_study import fingerprint
from score_study import logits, panel
from student_space import BUDGETS, REPEATS, labels, groups, draws, export_np

SIGNAL = "684f7fe1e03da96f27334c015cca2668d80bfe6150eb0176d85eacde864df464"
ROLES = ("teacher", "large", "nli")
SIZES = (len(BUDGETS),len(REPEATS))


def evidence(part):
    raw = np.load(f"out/{part}_nli.npz")["logits"].astype("d")
    score = raw[:, :, [0,2]] - raw[:, :, 1:2]
    return np.column_stack((score.mean(1), abs(score[:, 0]-score[:, 1])))


def values(role):
    if role=="nli":
        return evidence("train"), evidence("panel")
    base = "run" if role=="teacher" else "out"
    return logits(f"{base}/train_{role}.npz"), logits(f"out/panel_{role}.npz")


class CachedReference:
    def __init__(self, role, g, dom):
        self.x, self.z = values(role)
        self.role, self.g, self.dom = role, g, dom
        self.partitions = [3] if role=="nli" else [0,1,2,3]
        p = [np.flatnonzero(g==k) if k<3 else np.arange(len(g)) for k in self.partitions]
        self.scale = [(self.x[i].mean(0), self.x[i].std(0)) for i in p]
        assert all((sd>0).all() for _,sd in self.scale)
        assert self.x.shape[0]==4608 and self.z.shape[0]==N

    def params(self, indices, task_y):
        g = self.g[indices]
        x = self.x[indices]
        w = []
        for k,(mu,sd) in zip(self.partitions,self.scale):
            use = np.flatnonzero(g==k) if k<3 else np.arange(len(g))
            assert len(use)==(len(g)//3 if k<3 else len(g))
            assert task_y[use].sum()==0
            tol = 1e-9 if self.role=="nli" else 1e-10
            model = LogisticRegression(C=1.,tol=tol,max_iter=1000)
            model.fit((x[use]-mu)/sd,task_y[use])
            assert model.classes_.tolist()==[-1,1]
            weights = model.coef_[0]/sd
            offset = model.intercept_[0] - weights @ mu
            assert np.allclose(x[use]@weights+offset,model.decision_function((x[use]-mu)/sd))
            w.append(np.r_[weights,offset])
        return np.stack(w)

    def apply(self, params):
        if self.role=="nli":
            return self.z @ params[0,:-1] + params[0,-1]
        q = params[self.dom]
        return (self.z*q[:,:-1]).sum(1)+q[:,-1]


def run():
    warnings.filterwarnings("error",category=ConvergenceWarning)
    assert fingerprint(LOCK)==SIGNAL
    proof = read(LOCK)
    assert all(fingerprint(p)==h for p,h in proof["files"].items())
    y,g,dom = labels("train"),groups("train"),panel()
    data = np.load("fit/draws.npz")
    samples = draws(REPEATS)
    assert list(data["seeds"])==list(REPEATS)
    for n in BUDGETS:
        assert np.array_equal(data[str(n)], export_np(samples[n]))
    record = dict(lock=SIGNAL, plan=fingerprint("figures/CONTEXT.md"),
                  draws=fingerprint("fit/draws.npz"), script=fingerprint(__file__), files={}, audits={})
    with np.load(HEADS/"references.npz") as ref:
        for role in ROLES:
            model = CachedReference(role,g,dom)
            fixed = model.params(np.arange(len(g)),y)
            result = model.apply(fixed)
            tag = role if role=="nli" else role+"_calibrated"
            target = ref[tag]
            gap = float(abs(result-target).max())
            assert gap < 1.e-7 and np.array_equal(result>0,target>0)
            params = np.empty((*SIZES,*fixed.shape))
            logits_ = np.empty((*SIZES,N))
            for j,n in enumerate(BUDGETS):
                for s,ix in enumerate(data[str(n)]):
                    assert len(set(ix))==len(ix)==3*n
                    p = model.params(ix,y[ix])
                    params[j,s] = p
                    logits_[j,s] = model.apply(p)
            assert np.isfinite(params).all() and np.isfinite(logits_).all()
            name = DIR/("context_"+role+".npz")
            np.savez(name,params=params,logits=logits_,full=fixed)
            record["files"][str(name)]=fingerprint(name)
            record["audits"][role]=dict(full_logit_error=gap, inputs=int(model.z.shape[1]),
                                        num_fits=int(np.prod(SIZES)), columns=len(fixed))
            print(role, record["audits"][role],flush=True)
    (DIR/"context_fit.json").write_text(json.dumps(record,indent=2,sort_keys=True))


if __name__=="__main__":
    run()
