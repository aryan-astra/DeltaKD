"""Prepare a standalone, text-free Colab readout of the private paired decisions."""
import base64
import contextlib
from io import BytesIO,StringIO
from pathlib import Path
from hashlib import sha256

import nbformat as nb
import numpy as np
import pandas as pd

from confirmation.common import REPORT, FOLDER, LEVELS, GROUPS, cohorts, digest, save, read, check
from confirmation.seal import LOCK, open_sealed
from confirmation.grade import decision,ALL

OUT=FOLDER/"lab"
BOOK=OUT/"Results-DeltaKD.ipynb"

FORM='''#@title Compare the small model with another approach
training_pool="pool_1" #@param ["pool_1", "existing"]
labels_per_fit="average" #@param ["average","48","192","768"]
fits="mean" #@param ["mean","first"]
compare_against="score" #@param ["score","teacher_calibrated","gold","teacher","adaptive","third","score_matched","hidden_only","half","lookup","hard","cycle1","cycle2","scores_adaptive"]
summary=view(counts,methods,names,scores,training_pool,labels_per_fit,fits,compare_against)
'''


def packed():
    _,g,y=open_sealed()
    proof=read(REPORT/"decisions.json")
    assert proof["lock"]==digest(LOCK)
    check(proof["outputs"])
    sizes=[sum(g==i) for i in range(3)]
    cells=np.zeros((2,len(ALL),3,32,3,2,2,2),np.uint16)
    for i,p in enumerate(cohorts()):
        h=decision(p,"aligned")==y
        for j,k in enumerate(ALL):
            z=2*h+(decision(p,k)==y)
            for d in range(3):
                for c in (0,1):
                    part=z[:,:,(g==d)&(y==c)]
                    for a in (0,1):
                        for b in (0,1):
                            cells[i,j,:,:,d,c,a,b]=(part==2*a+b).sum(axis=2)
    data=BytesIO()
    np.savez_compressed(data,counts=cells,methods=np.array(ALL),sizes=np.array(sizes))
    return data.getvalue()


def notebook():
    OUT.mkdir(exist_ok=True)
    data=packed()
    payload=base64.b64encode(data).decode("ascii")
    book=nb.v4.new_notebook()
    book.metadata.kernelspec=dict(display_name="Python 3",language="python",name="python3")
    book.metadata.colab={"name":BOOK.name}
    m,c=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    book.cells=[
      m("# DeltaKD-20 results\n"
        "**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**\n\n"
        "Open this notebook in Google Colab on a CPU and choose Run all. All study counts are included. "
        "There is no model download, raw text or row-level answer key. Change the form to inspect a comparison. "
        "These are the results of a custom test of 34,816 pairs, with a shared panel across both training pools. "
        "No model is trained or selected here."),
      c("#@title Check the embedded data and reconstruct the scores\n"
        "from importlib.util import find_spec\n"
        "if find_spec('google.colab') is None: raise RuntimeError('Please use Google Colab.')\n"
        +Path("lab/recount.py").read_text()+
        "\ncounts,methods,sizes=read_counts("+repr(payload)+","+repr(sha256(data).hexdigest())+")\n"
        "names,scores=measure(counts,methods)\n"
        "print('Verified counts for',sum(sizes),'pairs and',len(methods),'methods.')"),
      m("## Compare results\n"
        "- **pool_1** uses fresh training examples. **existing** uses the original training pool.\n"
        "- **average** gives equal weight to 48, 192 and 768 labels. Each fit splits its labels equally between sources.\n"
        "- **mean** averages 32 individual fits. **first** shows the preassigned first draw at one label count. "
        "The exported heads use 192 labels.\n"
        "- **score** uses the teacher’s answer scores. **teacher_calibrated** is the larger teacher with equal labels. "
        "**gold** learns from labels alone. The final column averages the three datasets equally, including PAWS, "
        "which has fewer examples. The count of corrected errors has no such weighting."),
      c(FORM),
      m("## Reading the evidence\n"
        "The compact classifier learns from a teacher’s internal features and scores. On this panel it averaged "
        "about one point above score transfer. Comparisons with the larger teacher depend on the dataset. "
        "The adaptive blend failed its planned test. An expected loss for features on Redis also did not repeat. "
        "These numbers describe one benchmark design. Training had additional teacher inputs and development data. "
        "For the independent uncertainty check, use Check-Confirmation.zip.\n\n"
        "Prediction lock `"+digest(LOCK)+"`. This notebook reconstructs means and error swaps from counts. "
        "It cannot audit the underlying model outputs or regenerate confidence intervals.")
    ]
    for i,cell in enumerate(book.cells):
        cell.id="results-"+str(i)
    nb.validate(book)
    nb.write(book,BOOK)


def test():
    book=nb.read(BOOK,as_version=4)
    nb.validate(book)
    env={}
    for cell in book.cells:
        if cell.cell_type=="code":
            exec(compile(cell.source,"<results>","exec"),env)
    names,counts,scores,methods=[env[k] for k in ("names","counts","scores","methods")]
    ref=pd.read_csv(REPORT/"per_fit.csv",dtype={"budget":str}).set_index(
        ["pool","method","budget","draw"]).sort_index()
    seen=0
    for p,pool in enumerate(cohorts()):
        for i,k in enumerate(methods):
            for j,n in enumerate((*LEVELS,"all")):
                table=ref.loc[(pool,k,str(n))]
                truth=table[[*GROUPS,"macro"]].to_numpy()
                calc=scores[p,i,j] if n!="all" else scores[p,i].mean(axis=0)
                assert np.allclose(calc,truth,rtol=0,atol=1.e-9)
                seen+=len(table)
            with contextlib.redirect_stdout(StringIO()):
                env["view"](counts,methods,names,scores,pool,"192","first",k)
    assert seen==len(ref)
    swaps=pd.read_csv(REPORT/"export_swaps.csv")
    for r in swaps.itertuples():
        m=counts[cohorts().index(r.pool),methods.index(r.right),1,0,GROUPS.index(r.source)].sum(axis=0)
        assert m[1,0]==r.fixes and m[0,1]==r.losses
    save(OUT/"results_check.json",dict(notebook=digest(BOOK),verified_rows=seen,
            verified_swaps=len(swaps),lock=digest(LOCK),bytes=BOOK.stat().st_size))
    print("Verified",seen,"fit rows and",len(swaps),"paired changes",flush=True)


if __name__=="__main__":
    notebook()
    test()
