"""Rebuild the 512-question self fit from only student activations and expose a single seed."""
import json
import argparse
from pathlib import Path

import numpy as np
from data import ROOT, digest, save
from capture import collect, REVISIONS
from learn import features
from signals import normalize, target


def fit(x, logits):
    # Closed-form refit at the validation-selected setting. No teacher or key.
    z,offset,sd=normalize(x)
    mu=z.mean(1)
    a=mu.reshape(-1,len(sd))
    d=(z-mu[:,None]).reshape(-1,len(sd))
    rhs=a.T@target(logits).ravel()/len(a)
    penalty=np.eye(len(sd))*2.
    penalty[-1,-1]=0
    mat=(a.T@a)/len(a)+4*(d.T@d)/len(d)+penalty
    w=np.linalg.solve(mat,rhs).astype('f')/sd
    return w,offset@w


def rebuild():
    x,l=features('train')
    models=[]
    for seed in (17,42,73,101,432):
        ix=np.random.default_rng(seed).permutation(len(x))[:512]
        models.append(fit(x[ix],l[ix]))
    w,b=map(np.column_stack,zip(*models))
    dest=ROOT/'student.npz'
    with dest.open('xb') as f:
        np.savez(f,w=w[:,0],b=b[:,0])
    save(ROOT/'student.json',dict(model=REVISIONS['student'],seed=17,weights=digest(dest),
         train=digest(ROOT/'train_student.npz'),gamma=4.,ridge=2.,free_letter=True))
    return w,b


def grade_rebuild():
    w,b=rebuild()
    # The reference is consulted only after the independent fit is exported.
    with np.load(ROOT/'matched.npz') as m:
        assert m['names'][2]=='self_scores' and m['best'][2]==13
        np.testing.assert_allclose(w,m['w'][:,2::8],atol=5e-5)
        np.testing.assert_allclose(b,m['b'][:,2::8],atol=5e-5)
    results=[]
    for split in ('test','replica','story'):
        x,_=features(split)
        raw=x@w-np.stack([np.roll(b,r,axis=0) for r in range(4)])
        with np.load(ROOT/(split+'_matched_scores.npz')) as f:
            ref=f['p'][:,:,:,2::8]
        a=raw.argmax(2)
        n=int((a!=ref.argmax(2)).sum())
        results.append(dict(split=split,choices=a.size,changed=n,
                            max_error=float(np.max(np.abs(raw-ref)))))
    print(results,flush=True)
    save(ROOT/'independent_fit.json',results)


def predict(path,name):
    import re
    if not re.fullmatch('demo_[a-z0-9_]+',name):
        raise ValueError('Use a unique demo_ name')
    meta=json.loads((ROOT/'student.json').read_text())
    if tuple(meta['model'])!=REVISIONS['student'] or meta['weights']!=digest(ROOT/'student.npz'):
        raise ValueError('Wrong model or readout')
    rows=json.loads(path.read_text())
    if not isinstance(rows,list) or not rows or any(
        not isinstance(r,dict) or set(r)!={'question','options'} or
        not isinstance(r['question'],str) or not r['question'].strip() or
        not isinstance(r['options'],list) or len(r['options'])!=4 or
        any(not isinstance(o,str) or not o or o.strip()!=o for o in r['options']) or
        len(set(r['options']))!=4 for r in rows):
        raise ValueError('Expected a list of questions with four distinct options each')
    save(ROOT/(name+'.json'),rows)
    collect('student',[name],1)
    x,_=features(name)
    with np.load(ROOT/'student.npz') as m:
        scores=x[:,0]@m['w']-m['b']
    answers=[dict(choice='ABCD'[j],answer=r['options'][j],scores=a.tolist())
             for r,a,j in zip(rows,scores,scores.argmax(1))]
    save(ROOT/(name+'_answers.json'),answers)
    return answers


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['fit','check','predict'])
    parser.add_argument('--input',type=Path)
    parser.add_argument('--name',default='demo_student')
    args=parser.parse_args()
    if args.mode=='check':
        grade_rebuild()
    elif args.mode=='fit':
        rebuild()
    elif args.input is None:
        parser.error('--input is required for predictions')
    else:
        predict(args.input,args.name)
