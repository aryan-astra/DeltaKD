"""Check each held-out score against the saved predictions and one-order student demo."""
import json
import numpy as np
from data import ROOT, digest, save
from signals import labels
from verify import read, js
from matched import NAMES, SEEDS


def main():
    checks=[]
    for split in ('test','replica','story'):
        y=labels(split)
        with np.load(ROOT/(split+'_matched_scores.npz')) as f:
            assert list(f['methods'])==list(NAMES)
            assert list(f['seeds'])==list(SEEDS)
            assert np.array_equal(y,f['y'])
            chosen=f['p'].argmax(2).reshape(len(y),4,len(SEEDS),2,len(NAMES))
        success=chosen==y[:,None,None,None,None]
        source=[r for r in read('matched_seeds.csv') if r['split']==split]
        means=[r for r in read('matched_summary.csv') if r['split']==split]
        assert len(source)==40
        for row in source+means:
            if row['grid']=='control':
                continue
            pos=NAMES.index(row['method'])
            grid=['best','standard'].index(row['grid'])
            seed=SEEDS.index(int(row['seed'])) if 'seed' in row else slice(None)
            ok=success[:,:,seed,grid,pos]
            np.testing.assert_allclose(ok.mean(),float(row['accuracy']))
            np.testing.assert_allclose(ok.all(1).mean(),float(row['robust']))
        with np.load(ROOT/(split+'_calibration.npz')) as f:
            assert np.array_equal(y,f['y'])
            for row in read('calibration.csv'):
                if row['split']!=split:
                    continue
                key=row['method']
                ok=success[:,:,:,0,NAMES.index(key)] if key in NAMES else (
                    f[key].argmax(2)==y[:,None,None])
                np.testing.assert_allclose(ok.mean(),float(row['accuracy']))
                np.testing.assert_allclose(ok.all(1).mean(),float(row['robust']))
        # Number of training draws favoring the same method, descriptive only.
        by_seed=success[:,:,:,0].mean((0,1))
        checks.append(dict(split=split,n=len(y),total=success.size,
            wins_over_aligned=int((by_seed[:,2]>by_seed[:,0]).sum()),
            wins_over_labels=int((by_seed[:,2]>by_seed[:,3]).sum())))
        if split=='test':
            preds=np.array(['ABCD'.index(r['choice']) for r in js('demo_student_answers.json')])
            cached=chosen[::19,0,0,0,2]
            assert preds.shape==cached.shape
            checks[-1].update(demo_n=len(preds),changed=int((preds!=cached).sum()),
                         correct=int((preds==y[::19]).sum()),cached_correct=int((cached==y[::19]).sum()))
    assert js('student.json')['weights']==digest(ROOT/'student.npz')
    save(ROOT/'checked.json',checks)
    print(checks)


if __name__=='__main__':
    main()
