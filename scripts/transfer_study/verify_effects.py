"""Independent NumPy implementation for the compact, text-free research bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import csv
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 168380
N = 12288


def read():
    p = ROOT/"correctness.npz"
    manifest = json.loads((ROOT/"manifest.json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest["sha256"]
    with np.load(p,allow_pickle=False) as f:
        assert set(f.files)==set(manifest["arrays"])
        return {k: np.unpackbits(f[k], count=manifest["arrays"][k][-1], axis=-1).astype("d")
                for k in f.files},manifest


def effects(data):
    def across(k):
        return data[k].mean(0)
    raw = across("aligned")
    targets = {}
    def add(key, d, bound=0., adjust=False):
        assert d.shape[1]==N and len(d) in (1,5,32)
        targets[key] = (d,bound,adjust)
    for arm in ("score","score_matched","gold","gold_matched","reverse"):
        add("aligned - "+arm,raw-across(arm))
    null = (across("null0")+across("null1")+across("null2"))/3
    add("aligned - null",raw-null)
    for gold in ("gold20","gold28"):
        add("aligned64 - "+gold+"_256",data["aligned"][1]-data[gold][2],-1.,True)
    add("ordered25 - ordered28",data["ordered25"]-data["ordered28"],-1.,True)
    add("adapter features - scores",data["adapter_features"]-data["adapter_scores"],0.,True)
    return targets


def bootstrap(terms, reps):
    # Independent resampling engine using six multinomials, one per balanced class cell.
    # Each of 32 resampled training draws covers all budgets and all six cells together.
    rng = np.random.default_rng(SEED)
    counts = np.array([len(t[0]) for t in terms.values()])
    mat = np.vstack([t[0] for t in terms.values()]).T.copy()
    ends = np.cumsum(np.r_[0,counts])
    fixed, crossed = (np.empty((reps,len(counts))) for _ in range(2))
    unit = np.full(2048,1/2048)
    for lo in range(0,reps,128):
        h = min(lo+128,reps)
        w = rng.multinomial(2048,unit,size=(h-lo,6)).reshape(h-lo,N)
        current = (w.astype("d") @ mat)*(100/N)
        samples = {n:rng.multinomial(n,np.full(n,1/n),size=h-lo)/n for n in sorted(set(counts))}
        for j,n in enumerate(counts):
            by_fit = current[:,ends[j]:ends[j+1]]
            fixed[lo:h,j] = np.mean(by_fit,axis=1)
            crossed[lo:h,j] = (by_fit*samples[n]).sum(axis=1)
    return fixed,crossed


def main(reps=20000):
    start = time.monotonic()
    data,meta = read()
    terms = effects(data)
    assert set(terms)==set(meta["benchmarks"])
    fixed,crossed = bootstrap(terms,reps)
    rows=[]
    for j,(name,(d,bound,adjust)) in enumerate(terms.items()):
        p = .025/(3 if adjust else 1)
        fl,fh = np.quantile(fixed[:,j],[p,1-p])
        cl,ch = np.quantile(crossed[:,j],[p,1-p])
        m = meta["benchmarks"][name]
        point = float(100*d.mean())
        assert abs(point-m["point"])<1e-9
        discrepancy = max(abs(fl-m["lo"]),abs(fh-m["hi"]),abs(cl-m["fit_lo"]),abs(ch-m["fit_hi"]))
        passed = bool(min(fl,cl)>bound)
        rows.append(dict(test=name, change=point, fixed_low=fl,fixed_high=fh,crossed_low=cl,
                         crossed_high=ch, cutoff=bound, same_decision=passed==m["pass"],
                         passed=passed, max_endpoint_delta=discrepancy))
        print(f"{name:32s} {point:+7.3f}  [{cl:+7.3f},{ch:+7.3f}]  pass={passed}",flush=True)
    aux = dict(seed=SEED, repeats=reps, elapsed=time.monotonic()-start,
               all_decisions_match=all(r["same_decision"] for r in rows),
               max_endpoint_delta=max(r["max_endpoint_delta"] for r in rows))
    with (ROOT/"independent.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez(ROOT/"independent_draws.npz",fixed=fixed,crossed=crossed,names=np.array(list(terms)))
    (ROOT/"verification.json").write_text(json.dumps(aux,indent=2))
    print(aux)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps",type=int,default=20000)
    main(parser.parse_args().reps)
