"""Exploratory single-request replay. The original matched-batch comparison remains fixed."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from one_by_one import DEST, LOC
from registry import MAIN, DIR, N, LOCK, read
from metrics_study import strata, open_exam, columns
from intervals import sample
from restore_study import fingerprint


def main():
    rows, y = open_exam()
    source = LOC/"delta20.npz"
    info = read(DEST.with_suffix(".json"))
    assert info["sha256"]==fingerprint(DEST)==read(LOCK)["files"][str(DEST)]
    assert info["parent"]==fingerprint(source)
    with np.load(DEST) as f, np.load(source) as g:
        a, b = f["margin"], g["live"]
        assert np.array_equal(f["from_original"],g["subset"])
        assert np.array_equal(a[g["subset"]], g["solo"])
    assert a.shape==b.shape==(N,) and np.isfinite(a).all()
    changed = (a>0)!=(b>0)
    correct = y==(a>0)
    assert changed.sum()==info["changes"]
    table = []
    for k, ix in strata(rows).items():
        data = columns(a[ix][None], y[ix], None)
        delta = np.abs(a[ix]-b[ix])
        table.append(dict(subset=k, total=len(ix), flips=changed[ix].sum(),
               share=changed[ix].mean(), improved=(changed[ix]&correct[ix]).sum(),
               regressed=(changed[ix]&~correct[ix]).sum(), p99=np.quantile(delta,.99), max_change=delta.max(),
               **{key:v[0] for key,v in data.items()}))
    t = pd.DataFrame(table)
    t.to_csv(DIR/"single.csv", index=False)
    blocks = [np.flatnonzero((rows.domain.to_numpy()==g)&(y==c))
              for g in MAIN for c in (False, True)]
    effects = [correct.astype("d")-((b>0)==y),changed.astype("d"),correct.astype("d")]
    tags = ["accuracy_difference","flips","single_accuracy"]
    vals, fixed = sample([v[None] for v in effects],blocks,reps=20000,seed=841025)
    assert np.array_equal(vals,fixed)
    np.savez(DIR/"single_draws.npz",values=vals,measure=tags,seed=841025)
    summary = [dict(measure=tag, mean=100*v[np.concatenate(blocks)].mean(),
                    low=np.quantile(vals[:,i],.025), high=np.quantile(vals[:,i],.975))
               for i,(tag,v) in enumerate(zip(tags,effects,strict=True))]
    pd.DataFrame(summary).to_csv(DIR/"single_intervals.csv",index=False)
    print(summary)


if __name__=="__main__":
    main()
