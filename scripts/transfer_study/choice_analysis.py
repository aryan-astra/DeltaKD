"""Post-lock exploratory diagnostics. Reuse cached decisions without fitting any new model."""
import json
import numpy as np
import pandas as pd

from choice.data import ROOT, DATASETS
from choice.seal import LOCK
from components import read
from intervals import sample
from restore_study import fingerprint
from student_space import BUDGETS, REPEATS

DEST = ROOT/"summary"
CAL = ("student/raw","student/centered","teacher/raw","teacher/centered")
TRACK = (*CAL, *(f"{d}/{m}/{n}" for d in [20,28] for n in BUDGETS
                 for m in ("aligned","matched","tuned_score","gold","student_features")))


def read_choices():
    tables, comparisons, records, slices = [], [], [], []
    count = 0
    with np.load(DEST/"predictions.npz") as f:
        for name, (_, _, k) in DATASETS.items():
            y = np.array(read(ROOT/f"{name}_validation_key.json"))
            cells = {}
            slices.append(np.arange(count, count+len(y)))
            count += len(y)
            for model in TRACK:
                a, b, c = f[name+"/"+model].astype(int)
                single, rotated, dual = a==y, b==y, c==y
                cells[model] = single.astype("d")
                cells[model+"/two"] = dual.astype("d")
                cells[model+"/both"] = (single & rotated).astype("d")
                cells[model+"/stable"] = (a==b).astype("d")
                cells[model+"/stuck"] = (a==((b-1)%k)).astype("d")
                assert not ((a==b)&(a==((b-1)%k))).any()
                counts = np.column_stack([(a==i).sum(axis=1) for i in range(k)])
                assert (counts.sum(axis=1)==len(y)).all()
                hist = counts.mean(axis=0)
                for v in range(k):
                    records.append(dict(model=model, domain=name, slot=chr(65+v),
                                        selected=hist[v], correct_slot=(y==v).sum()))
                tables.append(dict(model=model, domain=name, n=len(y), fits=len(a),
                           single=single.mean(), second=rotated.mean(), two=dual.mean(),
                           same_answer=(a==b).mean(), same_letter=(a==((b-1)%k)).mean(),
                           top_letter=chr(65+hist.argmax()), top_share=hist.max()/len(y),
                           first_draw_correct=single[0].sum(), first_draw_accuracy=single[0].mean()))
            comparisons.append(cells)
    mat = {tag: np.hstack([c[tag] for c in comparisons]) for tag in comparisons[0]}
    pd.DataFrame(records).to_csv(DEST/"positions.csv", index=False)
    pd.DataFrame(tables).to_csv(DEST/"ordering.csv", index=False)
    return slices, mat


def run():
    assert fingerprint(LOCK)==read(DEST/"audit.json")["pinned"]
    slices, mat = read_choices()
    tests = {}
    def diff(a, b):
        tests[(a,b)] = mat[a]-mat[b]
    for m in ("student","teacher"):
        for stat in ("", "/stable", "/stuck", "/both", "/two"):
            diff(m+"/centered"+stat, m+"/raw"+stat)
        diff(m+"/centered/two", m+"/centered")
    for depth in (20,28):
        for n in BUDGETS:
            for model in ("aligned","matched","tuned_score"):
                a = f"{depth}/{model}/{n}"
                for ref in ("student/centered","student/raw","teacher/centered",
                            f"{depth}/gold/{n}",f"{depth}/student_features/{n}"):
                    diff(a,ref)
                if depth==28:
                    diff(a,f"20/{model}/{n}")
    fixed, crossed = sample(list(tests.values()), slices, reps=20000, seed=349002)
    ledger = []
    for j, ((first, second), v) in enumerate(tests.items()):
        fl, fh = np.quantile(fixed[:,j],[.025,.975])
        cl, ch = np.quantile(crossed[:,j],[.025,.975])
        z = {name:100*v[:,ix].mean() for name,ix in zip(DATASETS,slices,strict=True)}
        ledger.append(dict(left=first, right=second, difference=np.mean(list(z.values())),
                           fixed_lo=fl, fixed_hi=fh, crossed_lo=cl, crossed_hi=ch,
                           gain_items=(v>0).sum(axis=1).mean(), loss_items=(v<0).sum(axis=1).mean(), **z))
    np.savez(DEST/"calibration_samples.npz", fixed=fixed, crossed=crossed, seed=349002,
             order=np.array(list(tests)))
    table = pd.DataFrame(ledger)
    table.to_csv(DEST/"calibration.csv", index=False)
    print(table.iloc[:6].round(3).to_string(index=False))


if __name__=="__main__":
    run()
