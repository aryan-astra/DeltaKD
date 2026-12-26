"""Class-specific effects of feature transfer on duplicate question detection."""
import numpy as np
import pandas as pd
import chartstyle as cs
from lab.confirm_charts import pairs
from confirmation.common import REPORT,check,read

PANELS=[("existing","initial"),("existing","fresh"),("pool_1","fresh")]


def plot():
    check(read(REPORT/"extended_check.json")["files"])
    table=pd.read_csv(REPORT/"class_bands.csv",dtype={"budget":str})
    d=table[(table.budget=="all") & (table.source=="qqp") &
            (table.right=="score")].set_index(["pool","split","outcome"])
    def get(kind,i):
        row=d.loc[(*PANELS[i],kind)]
        return row.difference,row.crossed_lo,row.crossed_hi
    assert len(d)==6 and d.index.is_unique
    span=max(abs(d.crossed_lo.min()),d.crossed_hi.max())
    hi=max(5.8,np.ceil(span*2)/2+.2)
    lo=min(-2.2,np.floor(d.crossed_lo.min()*2)/2-.2)
    fig=cs.sheet("Error analysis   /   QQP","DeltaKD-20 rejected more false matches",
        "Relative to teacher scores alone. Each point is the change in the percentage of pairs correctly classified within one class.",(13.8,7.55))
    pairs(fig,("no","yes"),.279,
          ["Initial test · original training","Fresh test · original training","Fresh test · fresh training"],
          np.arange(np.ceil(lo),np.floor(hi)+1,1), (lo,hi), get,
          [("Correct rejection of nonmatches","Different"),("Recognition of true matches","Same")])
    cs.finish(fig,"false_matches",
        "Equal means over three label counts and 32 draws. Positive values favor alignment. The two fresh-test rows use the same questions.",
        "Exploratory crossed bands account for 1,098 contrasts. The proportion of real duplicates can vary in use.")


if __name__=="__main__":
    plot()
