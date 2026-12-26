"""Extract compact audit vectors. Excludes text, gold keys, case IDs, prompts and weights."""
from pathlib import Path
import json
import shutil
import sys
import zipfile
import numpy as np
import pandas as pd

from metrics_study import open_exam
from registry import DIR, MAIN, HEADS, LOCK
from restore_study import fingerprint

FOLDER = Path("recheck")


def make():
    rows,y = open_exam()
    # The new random order is within stratum and common to the paired models.
    rng = np.random.default_rng(50938)
    order = np.concatenate([rng.permutation(np.where((rows.domain.to_numpy()==g)&(y==label))[0])
                           for g in MAIN for label in (0,1)])
    assert len(order)==12288 and len(np.unique(order))==len(order)
    data = {}
    for method in ("aligned","score","score_matched","gold","gold_matched","reverse","null0",
                   "null1","null2","gold20","gold28"):
        with np.load(HEADS / "low" / (method+".npz")) as f:
            data[method] = ((f["panel"]>0)==y)[:,:,order]
    for method in ("ordered25","ordered28"):
        with np.load(HEADS/"full"/(method+".npz")) as f:
            data[method] = ((f["panel"]>0)==y)[:,order]
    for arm in ("features","scores"):
        predictions = []
        for seed in (281994,491031,491032,491033,491034):
            with np.load(f"out/adapter/{seed}_{arm}.npz") as z:
                predictions.append(((z["direct"]>0)==y)[order])
        data["adapter_"+arm] = np.stack(predictions)
    FOLDER.mkdir(exist_ok=True)
    target = FOLDER/"correctness.npz"
    np.savez_compressed(target, **{k:np.packbits(a,axis=-1) for k,a in data.items()})
    primary = pd.read_csv(DIR/"primary.csv")
    refs = {}
    for r in primary.itertuples():
        a = r.family=="practical"
        refs[r.comparison] = dict(point=r.difference, lo=r.fixed_adj_lo if a else r.fixed_lo,
            hi=r.fixed_adj_hi if a else r.fixed_hi, fit_lo=r.crossed_adj_lo if a else r.crossed_lo,
            fit_hi=r.crossed_adj_hi if a else r.crossed_hi, **{"pass":bool(r.passed)})
    report = dict(sha256=fingerprint(target), locked_predictions=fingerprint(LOCK),
                  arrays={k:list(a.shape) for k,a in data.items()},benchmarks=refs)
    (FOLDER/"manifest.json").write_text(json.dumps(report,indent=2))
    files = ("primary.csv","leaderboard.csv","latency_summary.csv")
    for f in files:
        shutil.copyfile(DIR/f,FOLDER/f)
    shutil.copyfile("verify_effects.py", FOLDER/"verify_effects.py")
    shutil.copyfile("RECHECK.md", FOLDER/"README.md")


def release():
    dest = Path("DeltaKD-Check.zip")
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(FOLDER.iterdir()):
            if p.is_file() and p.suffix in (".py",".md",".json",".csv",".npz") and p.name!="independent_draws.npz":
                archive.write(p,p.name)
    with zipfile.ZipFile(dest) as f:
        assert f.testzip() is None and "verification.json" in f.namelist()
    print(fingerprint(dest),dest.stat().st_size)


if __name__=="__main__":
    {"make":make,"release":release}[sys.argv[1]]()
