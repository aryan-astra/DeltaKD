"""Produce a single immutable run lock before feature collection on the test split."""
import time
from pathlib import Path
import numpy as np

from budget import low_data
from learn import fit
from data import ROOT, digest, save
from signals import labels, outcome


def inputs():
    src = Path(__file__).parent
    files = {name:digest(src / name) for name in (
        'capture.py', 'data.py', 'signals.py', 'budget.py', 'learn.py', 'freeze.py', 'PLAN.md')}
    for name in ['train.json', 'validation.json', 'test.json', 'sources.json',
                 'train_student.json','train_teacher.json','validation_student.json','model.npz']:
        files[name] = digest(ROOT/name)
    return files


def main():
    begin = time.monotonic()
    if any((ROOT/path).exists() for path in ('lock.json','model.npz','test_student.npz')):
        raise RuntimeError("Use a new run directory for a new experiment")
    bundle, Y, x, val = fit()
    keys, ws, rows = low_data(x,Y)
    dev = np.array([outcome(v,labels('validation')) for v in
                    (val@ws).transpose(3,0,1,2)])
    for j,k in enumerate(keys[:len(Y)]):
        print('Fixed',k,np.round(dev[j]*100,2))
    for size in (32,128,512,2048):
        subset=[j for j,k in enumerate(keys) if k.startswith(f'gold_{size}_')]
        print(size,'label budget',np.round(dev[subset].mean(0)*100,2))
    np.savez(ROOT/'model.npz', **bundle, fixed_names=keys, fixed_w=ws, fixed_dev=dev,
             label_subsets=rows)
    save(ROOT/'lock.json',dict(files=inputs(),total_seconds=time.monotonic()-begin))
    print('Frozen',digest(ROOT/'lock.json'))


if __name__=='__main__':
    main()
