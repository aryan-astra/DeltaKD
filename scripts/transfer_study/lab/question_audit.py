"""Create a stand-alone, aggregate-only recount of QQP errors from a restored experiment.

Read the signed-off margins without invoking any scorer. Compute AUC independently by
counting positive-negative rankings, including half credit for exact ties.
"""
from pathlib import Path
import base64
import contextlib
import io
import sys
import zlib

import nbformat as nb
import numpy as np
import pandas as pd

from confirmation.common import check, read, digest, REPORT, PRED, save
from confirmation.seal import open_sealed
from metrics_study import open_exam

POOLS=(("original","initial","existing"),("repeat","fresh","existing"),("new","fresh","pool_1"))
REFERENCES=("score","score_matched","teacher_calibrated")
CHOICE='''#@title Compare at all three label counts
panel="new" #@param ["original","repeat","new"]
baseline="score" #@param ["score","score_matched","teacher_calibrated"]
summary=summarize(data,panel,baseline)'''
INSPECT='''#@title Follow one training draw
total_labels=192 #@param [48,192,768] {type:"raw"}
draw=0 #@param {type:"slider",min:0,max:31,step:1}
pairs=inspect_draw(data,panel,baseline,total_labels,draw)'''


def margins(split,pool,name,take):
    if split=="fresh":
        z=np.load(PRED/pool/(name+".npy"),mmap_mode="r",allow_pickle=False)
    elif name=="teacher_calibrated":
        with np.load("grades/context_teacher.npz") as f:
            z=f["logits"]
    else:
        with np.load("out/answers/low/"+name+".npz") as f:
            z=f["panel"]
    x=z[:,:,take].copy()
    assert x.shape[:2]==(3,32) and np.isfinite(x).all()
    return x


def ranked(x,truth):
    low=np.sort(x[~truth])
    high=x[truth]
    # Each strict comparison contributes two, each tie contributes one.
    return int(np.searchsorted(low,high,side="left").sum()+np.searchsorted(low,high,side="right").sum())


def extract():
    _,ids,answers=open_sealed()
    first,y=open_exam()
    check(read(REPORT/"class_check.json")["outputs"])
    result=[]
    for label,split,pool in POOLS:
        take=(first.domain=="qqp").to_numpy() if split=="initial" else ids==0
        truth=(y if split=="initial" else answers)[take]
        n=int(truth.sum())
        assert 2*n==len(truth) and n==(2048 if split=="initial" else 8192)
        learner=margins(split,pool,"aligned",take)
        for k in REFERENCES:
            ref=margins(split,pool,k,take)
            for i,total in enumerate((48,192,768)):
                for j in range(32):
                    h,b=learner[i,j],ref[i,j]
                    hv=(h>0)==truth
                    bv=(b>0)==truth
                    r=dict(comparison=label,labels=total,draw=j,reference=k,pairs_per_class=n,
                           twice_concordant_aligned=ranked(h,truth),twice_concordant_reference=ranked(b,truth))
                    for name,mask in (("different",~truth),("same",truth)):
                        buckets=np.bincount(2*hv[mask]+bv[mask],minlength=4)
                        for col,value in zip(("neither","lost","fixed","both"),buckets):
                            r[name+"_"+col]=int(value)
                    result.append(r)
    return pd.DataFrame(result)


def build(out,counts):
    path=out/"qqp-counts.csv"
    counts.to_csv(path,index=False)
    payload=base64.b64encode(zlib.compress(path.read_bytes(),9)).decode()
    code=Path(__file__).with_name("question_counts.py").read_text()
    m,c=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    book=nb.v4.new_notebook()
    book.metadata.kernelspec={"name":"python3","display_name":"Python 3","language":"python"}
    book.metadata.colab={"name":"Verify-QQP.ipynb"}
    book.cells=[
      m("# DeltaKD-20 · How many false matches did it prevent?\n"
        "**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**\n\n"
        "Use a Google Colab CPU and choose Run all. The notebook includes aggregate counts, no raw questions, "
        "individual answer keys or weights. It runs offline after Colab starts.\n\n"
        "On our custom QQP samples, a **false match** is a pair labeled as different that the classifier called a duplicate. "
        "A lower false-match rate is useful only if we also check how many genuine duplicates the model finds."),
      c("#@title Verify and open the 864 rows of aggregate counts\n"
        "from importlib.util import find_spec\n"
        "if find_spec('google.colab') is None: raise RuntimeError('Please use Colab.')\n"
        +code+"\ndata=load_counts("+repr(payload)+","+repr(digest(path))+")\n"
        "print('Count file verified.')"),
      m("## 1. Compare two methods on exactly the same labeled questions\n"
        "- **new** uses fresh training and new questions. **repeat** reuses the original training pool with those same new questions. "
        "**original** uses the initial training pool and first test.\n"
        "- **score** learns from the teacher's answer scores with separately tuned settings. **score_matched** uses the settings "
        "of the aligned model. **teacher_calibrated** uses the larger teacher with access to the same labels.\n"
        "- Each row averages 32 paired draws. The label count is the total across the three training sources. "
        "The last row averages the rates across sizes before calculating the relative reduction."),
      c(CHOICE),
      m("## 2. Count the errors for a single fit\n"
        "For nonduplicates, subtract ‘Only reference correct’ from ‘Only DeltaKD correct’ to count how many false matches were avoided. "
        "For true duplicates the same subtraction gives the change in correctly recognized duplicates. "
        "Draw 0 at 192 labels is the preselected export for the aligned and tuned score methods."),
      c(INSPECT),
      m("## 3. What the averages mean\n"
        "With the new pool and tuned score reference, the false-match rate changed from 24.29% to 20.71%. "
        "The 3.58-point difference means about 36 fewer false matches per 1,000 nonduplicates. "
        "The relative drop is 100 × (1 − student rate / reference rate), evaluated before rounding. "
        "The recall difference was +0.62 points and the uncertainty interval included zero.\n\n"
        "AUC counts how often a genuine duplicate received a higher score than a nonduplicate, with half credit for ties. "
        "AUC helps check ordering separately from the yes/no threshold. AUC changes here are descriptive. "
        "The counts can reproduce the point estimates, not the resampling intervals. "
        "The error analysis came after the main results. There is no official QQP or TinkerBench score here.")
    ]
    for i,cell in enumerate(book.cells):
        cell.id="questions-"+str(i)
    nb.validate(book)
    dest=out/"Verify-QQP.ipynb"
    nb.write(book,dest)
    return dest


def audit(dest):
    book=nb.read(dest,as_version=4)
    nb.validate(book)
    env={}
    for cell in book.cells:
        if cell.cell_type=="code":
            exec(compile(cell.source,"<QQP>","exec"),env)
    ref=pd.read_csv(REPORT/"by_class.csv")
    ref=ref[ref.source=="qqp"].set_index(["pool","split","method","budget","draw"])
    data=env["data"]
    comparisons=0
    for label,split,pool in POOLS:
        part=data[data.comparison==label]
        for r in part.itertuples():
            for field,k in (("aligned","aligned"),("reference",r.reference)):
                target=ref.loc[(pool,split,k,r.labels//3,r.draw)]
                values=[getattr(r,c+"_"+field) for c in ("different","same","auc","accuracy")]
                assert np.allclose(values,target[["no","yes","auc","accuracy"]].to_numpy(dtype=float),atol=1.e-9,rtol=0)
                comparisons+=1
        for k in REFERENCES:
            with contextlib.redirect_stdout(io.StringIO()):
                env["summarize"](data,label,k)
                env["inspect_draw"](data,label,k,192,0)
    assert comparisons==1728
    stats=dict(compared=comparisons,counts=digest(dest.parent/"qqp-counts.csv"),book=digest(dest),
               original=digest("blind/predictions.json"),repeat=digest("replication/lock.json"))
    save(dest.parent/"question_audit.json",stats)
    print("Independently matched all",comparisons,"source comparisons.")


if __name__=="__main__":
    folder=Path(sys.argv[1])
    folder.mkdir()
    audit(build(folder,extract()))
