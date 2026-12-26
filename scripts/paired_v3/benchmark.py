"""Export without teacher weights, replay cached scores, then time fresh calls."""
import time
from pathlib import Path

import numpy as np
import torch

from student import predict, load_model, SOURCES
from fit3 import RUN, MODES, states
from features import js, ROOT
from items import sha, save


def export():
    out = {}
    with np.load(RUN/'heads.npz') as f:
        for mode in MODES:
            for group in SOURCES:
                w = f[mode+'.'+group+'.score']
                assert np.allclose(w, w[:, :1])
                out[mode+'_'+group] = w[:,0].astype('f')
    with Path('projection.npz').open('xb') as f:
        np.savez(f,**out)


def main():
    export()
    model,tok = load_model('student')
    torch.set_num_threads(2)
    rows = js(ROOT/'reserved.json')
    with np.load('projection.npz') as f:
        heads = dict(f)
    with np.load(RUN/'final_scores.npz') as f:
        domain = f['domain']
        ref = {mode:f[mode+'_score'][:,0] for mode in MODES}
    with np.load(ROOT/'reserved_student.npz') as f:
        h = f['h'].astype('d')
    rng = np.random.default_rng(35377)
    sel = np.concatenate([rng.choice(np.flatnonzero(domain==g),64,replace=False) for g in SOURCES])
    data = [rows[i] for i in sel]
    info = dict(indices=sel.tolist(), n=len(data), gpu=torch.cuda.get_device_name(),
                sha=sha('projection.npz'), bytes=Path('projection.npz').stat().st_size)
    for mode in MODES:
        values = np.full(len(rows),np.nan)
        for group in SOURCES:
            m = domain==group
            w = heads[mode+'_'+group]
            values[m] = states(h[m],mode).reshape(m.sum(),-1)@w[:-1]+w[-1]
        assert np.isfinite(values).all()
        changes = int(((values>0)!=(ref[mode]>0)).sum())
        info[mode] = dict(cached_changes=changes, seconds=[], predictions=[], flips=[])
        predict(model,tok,heads,data,mode)
    for i in range(6):
        for mode in (MODES if i%2==0 else MODES[::-1]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            values,count = predict(model,tok,heads,data,mode)
            torch.cuda.synchronize()
            dt = time.perf_counter()-start
            report = info[mode]
            report['seconds'].append(dt)
            report['tokens'] = count
            report['predictions'].append(values.tolist())
            report['flips'].append(int(((values>0)!=(ref[mode][sel]>0)).sum()))
    for mode in MODES:
        report = info[mode]
        report['median'] = float(np.median(report['seconds']))
        print(mode, {k:v for k,v in report.items() if k!='predictions'})
    info['speedup'] = info['two']['median']/info['one']['median']
    print('speedup', info['speedup'], 'bytes',info['bytes'])
    save(RUN/'timing.json',info)


if __name__ == '__main__':
    main()
