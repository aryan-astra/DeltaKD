"""Stress-test the scoring math on synthetic, unequal source sizes without any real outcomes."""
from unittest.mock import patch
import numpy as np
import pandas as pd

from confirmation.grade import ALL, GROUPS, LEVELS, SEEDS, outcomes, paired, crosscheck


def main():
    rng=np.random.default_rng(294325)
    g=np.repeat(np.arange(3),[216,46,216])
    y=np.arange(len(g))%2==0
    z={k:rng.integers(0,2,size=(len(LEVELS),len(SEEDS),len(g))).astype(bool) for k in ALL}
    with patch("confirmation.grade.decision",side_effect=lambda p,name:z[name]):
        ok,stats,summary,details=outcomes("toy",g,y)
    t,d,f,c=paired("toy",ok,g,y,512)
    crosscheck(pd.DataFrame(details),t)
    for r in summary:
        if r["budget"]=="all":
            v=ok[r["method"]]
            exact=100*np.mean([v[:,:,g==i].mean() for i in range(3)])
            assert abs(exact-r["macro"])<1.e-9 and abs(r["items"]-100*v.mean())<1.e-9
    assert sum(r["question"]=="dependence" for r in t)==4
    assert sum(r["question"]=="improvement" for r in t)==6
    assert np.array_equal(f[:,-6:],c[:,-6:])
    assert not np.array_equal(f[:,0],c[:,0])
    for j,r in enumerate(t):
        assert abs(f[:,j].mean()-r["difference"])<1.3
    print(len(t),"contrasts passed, including unequal source sizes and the first draw")


if __name__=="__main__":
    main()
