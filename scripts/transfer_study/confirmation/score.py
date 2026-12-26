"""Score the unpublished cohort without reading its answers. All stored margins use float64."""
import sys
from pathlib import Path
import time
import numpy as np
import torch

from confirmation.common import (DATA, CACHE, CODE, PRED, LEVELS, SEEDS, read, save, domains,
                                cohorts, digest, check, bind, check_key)
from confirmation.compile import BASE, METHODS, MIX, RELEASE, combine, gates, normalizers, arrays, export

REFERENCES=("teacher","teacher_calibrated")
ALL=METHODS+REFERENCES
DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def cache(kind):
    p=CACHE/("held_"+kind+".npz")
    m=read(p.with_suffix(".json"))
    assert m["sha256"]==digest(p) and m["rows_hash"]==digest(DATA/"held.json")
    return p


def write(folder,name,q):
    size=len(LEVELS)*len(SEEDS)
    assert q.shape[1]==size and q.dtype==np.float64 and np.isfinite(q).all()
    f=folder/(name+".npy")
    np.save(f,q.T.reshape(len(LEVELS),len(SEEDS),-1))
    return f


def direct(x,ix,folded):
    out=torch.empty((len(x),folded.shape[2]),dtype=torch.float64,device=DEVICE)
    for j,idx in enumerate(ix):
        w=torch.as_tensor(folded[j],device=DEVICE)
        out[idx]=x[idx]@w[:-1]+w[-1]
    return out.cpu().numpy()


def head_file(pool):
    f=PRED/(pool+"_export.json")
    check(read(f)["files"])
    return f


def students(pool,domain):
    tag=PRED/f"{pool}_student.json"
    if tag.exists():
        check(read(tag)["files"])
        return
    weights=PRED/f"{pool}_weights.npz"
    directory=PRED/pool
    directory.mkdir(exist_ok=True)
    cachefile=cache("student")
    manifest=[head_file(pool),weights,cachefile,CODE/"score.py",CODE/"compile.py"]
    with np.load(cachefile) as f:
        hidden=f["states"].reshape(len(domain),-1)
        original=f["delta20"]
    assert hidden.shape==(len(domain),2048)
    x=torch.as_tensor(hidden,dtype=torch.float64,device=DEVICE)
    ix=[torch.as_tensor(np.flatnonzero(domain==k),device=DEVICE) for k in range(3)]
    start=time.monotonic()
    errors={}
    stored={}
    idx=LEVELS.index(64)*len(SEEDS)
    with np.load(weights,allow_pickle=False) as z:
        gate=gates(z)
        for k,w in combine(z):
            margins=direct(x,ix,w)
            if k in ("aligned","score","score_matched"):
                stored[k]=margins/normalizers(z,k)[domain]
            if k in MIX:
                a="score_matched" if k=="scores_adaptive" else "aligned"
                rate=gate[k].T[domain]
                expected=stored[a]*(1-rate)+stored["score"]*rate
                errors["linear_"+k]=float(abs(margins-expected).max())
            if k in RELEASE:
                with np.load(PRED/f"{pool}_{k}_64.npz") as one:
                    peak=0.
                    for i in range(0,len(hidden),512):
                        g=domain[i:i+512]
                        q=(hidden[i:i+512].astype("d")*one["w"][g]).sum(1)+one["bias"][g]
                        peak=max(peak,float(abs(q-margins[i:i+512,idx]).max()))
                    errors["export_"+k]=peak
            if pool=="existing" and k=="aligned":
                errors["match_main"]=float(abs(original-margins[:,idx]).max())
                assert np.array_equal(original>0,margins[:,idx]>0)
            manifest.append(write(directory,k,margins))
    assert max(errors.values())<1e-8,errors
    record=dict(files=bind(manifest),errors=errors,seconds=time.monotonic()-start,device=DEVICE,
                rows=len(domain),methods=list(METHODS))
    save(tag,record)
    print(pool,len(METHODS),"student systems",max(errors.values()),round(record["seconds"],2),flush=True)


def teachers(pool,domain):
    tag=PRED/f"{pool}_teacher.json"
    if tag.exists():
        check(read(tag)["files"])
        return
    cachefile=cache("teacher")
    weights=PRED/f"{pool}_weights.npz"
    directory=PRED/pool
    directory.mkdir(exist_ok=True)
    files=[head_file(pool),weights,cachefile,CODE/"score.py"]
    with np.load(cachefile) as f:
        raw=f["logits"].astype("d")
        scores=raw[:,:,1]-raw[:,:,0]
    with np.load(weights) as z:
        reg=np.concatenate([z[f"calibrated_{n}"] for n in LEVELS],axis=2)
        pooled=z["teacher_mean"]
    ids=np.eye(3)[domain]
    adjusted=scores-ids@pooled
    raw=np.repeat((adjusted[:,0]-adjusted[:,1])[:,None],reg.shape[-1],1)
    files.append(write(directory,"teacher",raw))
    pred=np.empty_like(raw)
    for k in range(3):
        sel=domain==k
        pred[sel]=scores[sel]@reg[k,:-1]+reg[k,-1]
    files.append(write(directory,"teacher_calibrated",pred))
    save(tag,dict(files=bind(files),rows=len(domain),methods=list(REFERENCES)))
    print(pool,"teacher scores saved",flush=True)


def run(which):
    check_key()
    torch.set_num_threads(2)
    entries=read(DATA/"held.json")
    assert all("y" not in r and "label" not in r for r in entries)
    g=domains(entries)
    for pool in cohorts():
        export(pool)
        {"student":students,"teacher":teachers}[which](pool,g)


if __name__=="__main__":
    run(sys.argv[1])
