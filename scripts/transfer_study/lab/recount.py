"""Recount accuracy, corrected errors and introduced errors from grouped counts only."""
from io import BytesIO
import base64
import hashlib
import numpy as np
import pandas as pd


def read_counts(payload,expected):
    raw=base64.b64decode(payload,validate=True)
    assert hashlib.sha256(raw).hexdigest()==expected
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        counts=z["counts"].astype("int64")
        methods=z["methods"].tolist()
        sizes=z["sizes"].tolist()
    assert len(set(methods))==len(methods)==15
    assert counts.shape==(2,15,3,32,3,2,2,2)
    assert sizes==[16384,2048,16384]
    assert (counts>=0).all()
    assert np.all(counts.sum((-2,-1))==np.asarray(sizes)[:,None]//2)
    # Last two axes indicate whether the student and reference answered correctly.
    assert np.all(counts.sum(-1)==counts[:,:1].sum(-1))
    a=counts[:,methods.index("aligned")]
    assert not np.any(a[...,0,1]) and not np.any(a[...,1,0])
    return counts,methods,sizes


def measure(counts,methods):
    n=counts.sum(axis=(-2,-1))
    rate=100*counts[...,1].sum(axis=-1)/n
    per_source=rate.mean(axis=-1)
    macro=per_source.mean(axis=-1)
    names=["QQP","PAWS","Redis","Equal mean"]
    scores=np.concatenate((per_source,macro[...,None]),axis=-1)
    change=100*(counts[...,1,0]-counts[...,0,1])/n
    gap=change.mean(axis=(-1,-2))
    assert np.allclose(macro+gap,macro[:,methods.index("aligned")][:,None],rtol=0,atol=1e-10)
    return names,scores


def view(counts,methods,names,scores,pool,total,mode,reference):
    p=["existing","pool_1"].index(pool)
    if total=="average":
        if mode=="first":
            raise ValueError("Choose a label count to view one fitted model.")
        a=scores[p].mean(axis=(1,2))
    else:
        i=["48","192","768"].index(str(total))
        a=scores[p,:,i,0] if mode=="first" else scores[p,:,i].mean(axis=1)
    focus=["aligned","score","score_matched","teacher_calibrated","teacher","gold","adaptive","third"]
    if reference not in focus:
        focus.append(reference)
    labels={"aligned":"DeltaKD-20","score":"Teacher scores only","score_matched":"Scores, matched settings",
            "teacher_calibrated":"Teacher with equal labels","teacher":"Teacher with offsets",
            "gold":"Labels only","adaptive":"Adaptive blend","third":"Fixed one-third scores"}
    frame=pd.DataFrame(a,index=methods,columns=names).loc[focus].rename(index=labels)
    h,r=methods.index("aligned"),methods.index(reference)
    diff=a[h]-a[r]
    print(f"DeltaKD-20 minus {labels.get(reference,reference)} in percentage points")
    print("   ".join(f"{name} {x:+.2f}" for name,x in zip(names,diff)))
    if mode=="first":
        table=counts[p,r,i,0].sum(axis=1)
        repairs=table[:,1,0]
        losses=table[:,0,1]
        assert np.allclose(100*(repairs-losses)/table.sum(axis=(-2,-1)),diff[:-1])
        review=pd.DataFrame({"Corrected":repairs,"Introduced":losses,
                             "Net":repairs-losses},index=names[:-1])
        print("\nWhere the student and this reference disagreed")
        print(review.to_string())
    print("\nAccuracy (%)")
    print(frame.to_string(float_format=lambda x:f"{x:.2f}"))
    return frame
