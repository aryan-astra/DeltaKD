"""Score frozen methods and compute uncertainty by resampling whole questions."""
import csv
import json
import re

import numpy as np

from data import ROOT, digest, save
from freeze import inputs
from learn import features, SEED
from signals import adjust, labels


def export(name, rows):
    with (ROOT / name).open('x',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scores():
    lock=json.loads((ROOT/'lock.json').read_text())
    if inputs()!=lock['files']:
        raise ValueError('Input or locked settings changed')
    with np.load(ROOT/'model.npz') as m:
        x,d=features('test')
        g=adjust(x,m['b'])/m['sd']
        pred={'raw':d, 'centered':adjust(d,m['b'][:,-1])}
        for j,name in enumerate(m['names']):
            pred[str(name)] = g@m['w'][:,j]
        for j,name in enumerate(m['fixed_names']):
            pred['fixed_'+str(name)] = g@m['fixed_w'][:,j]
        # No additional model call for either one-order method.
        pred['four_calls']=np.repeat(d.mean(axis=1,keepdims=True),4,axis=1)
    if not all(np.isfinite(z).all() for z in pred.values()):
        raise ValueError('Non-finite prediction')
    return pred


def outcomes(scores, y):
    choice=scores.argmax(-1)
    good=choice==y[:,None]
    return np.column_stack((good.mean(1),good.all(1),good[:,0],
                            (choice==choice[:,:1]).all(1),
                            scores.mean(1).argmax(1)==y))


def bootstrap(delta, seed=SEED):
    rng=np.random.default_rng(seed)
    n=len(delta)
    draws=[]
    for _ in range(50):
        ix=rng.integers(n,size=(200,n))
        count=np.zeros((200,n), dtype='f')
        np.add.at(count,(np.arange(200)[:,None],ix),1.)
        draws.append((count@delta)/n)
    return np.quantile(np.concatenate(draws),[.025,.975],axis=0)


def groups(rows):
    task=np.array([r['task'] for r in rows])
    seen=set()
    for part in ('train','validation','test'):
        for r in json.loads((ROOT/(part+'.json')).read_text()):
            if r['uid'] in seen:
                raise ValueError('Repeated question')
            seen.add(r['uid'])
    flags = re.compile(r'\b(?:all|none|both|any|each) (?:of )?(?:the )?(?:above|below|following)\b|'
                       r'\b(?:both|choice|options?)\s+[(]?[ABCD][)]?\b|\b[ABCD] (?:and|or) [ABCD]\b', re.I)
    plain=np.array([not any(flags.search(o) for o in r['options']) for r in rows])
    arc=np.isin(task,['easy','hard'])
    return dict(all=np.ones(len(task),dtype=bool),arc=arc, transfer=~arc,
                plain=plain,**{k:task==k for k in ('easy','hard','book','sciq')})

def main():
    pred=scores()
    rows=json.loads((ROOT/'test.json').read_text())
    cohorts=groups(rows)
    y=labels('test')
    ans={k:outcomes(z,y) for k,z in pred.items()}
    for size in (32,128,512,2048):
        ans[f'budget_{size}']=np.mean([v for k,v in ans.items()
                                       if k.startswith(f'fixed_gold_{size}_')],axis=0)
    np.savez_compressed(ROOT/'scores.npz',uids=np.array([r['uid'] for r in rows]),
                        task=np.array([r['task'] for r in rows]),y=y, **pred)
    metrics=('accuracy','robust','initial','consistent','ensemble')
    stats=[]
    tests=[]
    for name,mask in cohorts.items():
        for method,a in ans.items():
            vals=dict(zip(metrics,a[mask].mean(0)))
            if method=='four_calls':
                vals=dict(accuracy=vals['ensemble'])
            stats.append(dict(cohort=name,n=int(mask.sum()),method=method,**vals))
        comparisons=[('aligned',k) for k in
                     ['raw','centered','labels','shuffled','teacher_once','teacher_scores',
                      'unweighted','self_aligned','self_scores','combined','mixed','teacher_vote']]
        comparisons += [('fixed_aligned','fixed_'+k)
                        for k in ['labels','self_aligned','self_scores','teacher_scores']]
        comparisons += [('fixed_aligned','budget_'+str(z)) for z in (32,128,512,2048)]
        comparisons += [('self_scores','labels'),('self_scores','centered'),
                        ('self_aligned','labels'),('teacher_scores','labels')]
        cols=[(a,b,k) for a,b in comparisons for k in (0,1)]
        cols += [('aligned','four_calls',0)]
        delta=np.array([ans[a][mask,k]-ans[b][mask,k] for a,b,k in cols],dtype='f').T
        low,high=bootstrap(delta)
        for j,(a,b,k) in enumerate(cols):
            tests.append(dict(cohort=name,n=int(mask.sum()),method=a,control=b,
                              metric=metrics[k],difference=float(delta[:,j].mean(dtype='d')),
                              low=float(low[j]),high=float(high[j]),
                              wins=int((delta[:,j]>0).sum()),losses=int((delta[:,j]<0).sum())))
        print(name,int(mask.sum()),'accuracy / all four',flush=True)
        for key in ['raw','centered','labels','aligned','self_scores','teacher_scores','four_calls']:
            print(key, np.round(100*ans[key][mask,:1 if key=='four_calls' else 2].mean(0),3))
    export('scores.csv',stats)
    export('contrasts.csv',tests)
    primary=[r for r in tests if r['cohort']=='arc' and r['method']=='aligned'
             and r['control'] in ('centered','labels','teacher_scores','self_aligned')]
    assert len(primary)==8
    save(ROOT/'decisions.json',dict(
        superiority=all(r['low']>0 for r in primary),
        within_margins=all(r['low'] > (-.01 if r['metric']=='accuracy' else -.02)
                           for r in primary if r['control']=='labels'),
        primary=primary,
        lock=digest(ROOT/'lock.json'),test=digest(ROOT/'test_student.npz')))
    print('Saved all paired results')


if __name__=='__main__':
    main()
