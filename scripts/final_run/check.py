"""Replay the winning full exported adapter once, without reading labels."""
import time
import torch
import numpy as np
from demo import load,classify
from prefix import read
from fetch import ROOT
from items import sha,save


def main():
    assert all(sha(k)==v for k,v in read(ROOT/'locked.json').items())
    model,tok=load()
    rows=read(ROOT/'test.json')
    name=read(ROOT/'selection.json')['winner']
    with np.load(ROOT/'predictions.npz') as f:
        ref=f[name]
    classify(model,tok,rows[:24])
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    result=classify(model,tok,rows)
    seconds=time.perf_counter()-start
    changed=np.flatnonzero((result>0)!=(ref>0))
    np.save(ROOT/'export.npy',result)
    meta=dict(model=name,seconds=seconds,flips=changed.tolist(),n=len(rows),
              digest=sha(ROOT/'export.npy'),hardware=torch.cuda.get_device_name(),
              peak_mib=torch.cuda.max_memory_allocated()/2**20)
    save(ROOT/'live.json',meta)
    print('Export',name,len(rows),'changes',len(changed),'time',seconds,flush=True)


if __name__=='__main__':
    main()
