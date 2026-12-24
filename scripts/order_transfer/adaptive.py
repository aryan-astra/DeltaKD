"""Secondary replay. Fit stopping rules to four-pass decisions on development only."""
import json
import sys

import numpy as np
from data import ROOT, digest, save
from learn import features
from signals import adjust
from grade import bootstrap, export, groups


def options(split):
    with np.load(ROOT/'model.npz') as m:
        x, raw = features(split)
        centered = adjust(raw, m['b'][:,-1])
        g = adjust(x,m['b'])/m['sd']
        methods = {'centered':centered}
        for key in ('aligned','labels','self_scores'):
            w = m['w'][:,list(m['names']).index(key)]
            methods[key] = g@w
        return methods, raw.mean(1).argmax(1)


def step(score):
    top=np.sort(score,axis=-1)
    return score.argmax(-1),top[:,:,-1]-top[:,:,-2]


def policy(score, fallback, t1, t2):
    a,m = step(score)
    b,k = step((score+np.roll(score,2,axis=1))/2)
    # An opposite rotation puts all answers in a different pair of slots.
    pred=np.where(m>=t1,a,np.where(k>=t2,b,fallback[:,None]))
    calls=np.where(m>=t1,1,np.where(k>=t2,2,4))
    return pred,calls


def tune():
    if (ROOT/'scores.npz').exists():
        raise RuntimeError('Only tune on validation before scoring')
    methods,vote=options('validation')
    configs={}
    for key,score in methods.items():
        _,first=step(score)
        _,second=step((score+np.roll(score,2,axis=1))/2)
        def grid(a):
            return np.r_[np.quantile(a,np.arange(0,1,.025)),a.max()+1000]
        results=[]
        for t1 in grid(first):
            for t2 in grid(second):
                pred,calls=policy(score,vote,t1,t2)
                results.append((calls.mean(),(pred!=vote[:,None]).mean(),float(t1),float(t2)))
        for tol in (.02,.05,.10):
            best=min(r for r in results if r[1]<=tol)
            configs[f'{key}_{int(100*tol)}']=dict(method=key,calls=best[0],disagreement=best[1],
                                                    t1=best[2],t2=best[3])
            print(key,tol,best[:2])
    save(ROOT/'stopping.json',dict(configs=configs, lock=digest(ROOT/'lock.json')))


def evaluate():
    methods,vote=options('test')
    rows=json.loads((ROOT/'test.json').read_text())
    y=np.array([r['label'] for r in rows])
    cfg=json.loads((ROOT/'stopping.json').read_text())
    assert cfg['lock']==digest(ROOT/'lock.json')
    records=[]
    saved={}
    for key,p in cfg['configs'].items():
        pred,calls=policy(methods[p['method']],vote,p['t1'],p['t2'])
        saved[key]=np.stack([pred,calls]).astype('i1')
    for group,mask in groups(rows).items():
        delta=np.stack([(p[0]==y[:,None]).mean(1)-(vote==y) for p in saved.values()],axis=1)
        lo,hi=bootstrap(delta[mask].astype('f'))
        for j,(key,(p,c)) in enumerate(saved.items()):
            result=dict(group=group,policy=key,n=int(mask.sum()),calls=c[mask].mean(),
                        agreement=(p==vote[:,None])[mask].mean(),accuracy=(p==y[:,None])[mask].mean(),
                        delta=delta[mask,j].mean(),low=lo[j],high=hi[j])
            records.append(result)
            if group=='all':
                print(key, np.round(list(result.values())[3:],4))
    export('stopping.csv', records)
    np.savez_compressed(ROOT/'routes.npz',**saved)


if __name__=='__main__':
    {'tune':tune,'evaluate':evaluate}[sys.argv[1]]()
