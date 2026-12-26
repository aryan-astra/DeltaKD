"""Recalculate the changes in false matches from paired aggregate counts."""
from io import BytesIO
import hashlib
import base64
import zlib
import numpy as np
import pandas as pd


def load_counts(payload,digest):
    blob=zlib.decompress(base64.b64decode(payload,validate=True))
    if hashlib.sha256(blob).hexdigest()!=digest:
        raise ValueError("Unexpected count file")
    t=pd.read_csv(BytesIO(blob))
    index=["comparison","labels","draw","reference"]
    assert not t.duplicated(index).any() and len(t)==864
    assert (t.groupby(index[:-2]+["reference"]).size()==32).all()
    for group in ["different","same"]:
        cols=[group+"_"+s for s in ["both","fixed","lost","neither"]]
        count=t[cols]
        assert (count>=0).all().all() and count.sum(axis=1).eq(t.pairs_per_class).all()
        correct=count[cols[0]]+count[cols[1]]
        ref=count[cols[0]]+count[cols[2]]
        t[group+"_aligned"]=100*correct/t.pairs_per_class
        t[group+"_reference"]=100*ref/t.pairs_per_class
        t[group+"_change"]=100*(correct-ref)/t.pairs_per_class
        assert np.allclose(t[group+"_change"],100*(count[cols[1]]-count[cols[2]])/t.pairs_per_class)
    for k in ("aligned","reference"):
        t["auc_"+k]=50*t["twice_concordant_"+k]/(t.pairs_per_class**2)
        t["false_"+k]=100-t["different_"+k]
        t["accuracy_"+k]=(t["different_"+k]+t["same_"+k])/2
    return t


def summarize(counts,comparison,reference):
    a=counts[(counts.comparison==comparison)&(counts.reference==reference)]
    assert len(a)==96
    z=a.groupby("labels").mean(numeric_only=True)
    z.loc["mean"]=z.mean()
    # Each fit has the same number of negative examples within a panel.
    ans=pd.DataFrame({"Reference false %":z.false_reference,
                      "Student false %":z.false_aligned,
                      "Fewer / 1,000":10*z.different_change,
                      "Relative drop %":100*(1-z.false_aligned/z.false_reference),
                      "Recall change":z.same_change,
                      "AUC change":z.auc_aligned-z.auc_reference,
                      "Accuracy change":z.accuracy_aligned-z.accuracy_reference})
    print("Panel",comparison," // Reference",reference)
    print("Percentages use nonduplicates as the denominator for false matches.")
    print("Changes in recall, AUC and accuracy are percentage points.")
    print(ans.to_string(float_format=lambda x:f"{x:.2f}"))
    print("Fewer false matches in",int((a.different_change>0).sum()),"of 96 paired fits.")
    print("The draws reuse examples. They are not 96 independent trials.")
    return ans


def inspect_draw(counts,comparison,reference,total=192,draw=0):
    r=counts[(counts.comparison==comparison)&(counts.reference==reference)&
             (counts.labels==total)&(counts.draw==draw)]
    assert len(r)==1
    row=r.iloc[0]
    print("Label count",int(row.labels)," // Draw",draw," // Pairs per class",int(row.pairs_per_class))
    print("Each row below contains all pairs in that class.")
    values=[]
    for c in ("different","same"):
        values.append([int(row[c+"_"+k]) for k in ("both","fixed","lost","neither")])
    out=pd.DataFrame(values,index=["Nonduplicates","True duplicates"],
        columns=["Both correct","Only DeltaKD correct","Only reference correct","Both wrong"])
    print(out.to_string())
    return out
