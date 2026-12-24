"""Grade the untouched follow-up with the original weights and thresholds."""
import json
import numpy as np
from data import ROOT, digest, save
from signals import adjust, labels
from adaptive import policy
from learn import features
from grade import bootstrap, export, outcomes


def main():
    meta=json.loads((ROOT/'replica_lock.json').read_text())
    assert meta['original']==digest(ROOT/'lock.json')
    assert meta['stopping']==digest(ROOT/'stopping.json')
    assert meta['replica']==digest(ROOT/'replica.json')
    assert json.loads((ROOT/'lock.json').read_text())['files']['model.npz']==digest(ROOT/'model.npz')
    rows=json.loads((ROOT/'replica.json').read_text())
    x,raw=features('replica')
    vote=raw.mean(1).argmax(1)
    y=labels('replica')
    preds={'raw':raw}
    with np.load(ROOT/'model.npz') as m:
        preds['centered']=adjust(raw,m['b'][:,-1])
        g=adjust(x,m['b'])/m['sd']
        for prefix in ('','fixed_'):
            vals=g@m[prefix+'w']
            for j,name in enumerate(m[prefix+'names']):
                preds[prefix+str(name)]=vals[:,:,:,j]
    metrics={k:outcomes(p,y) for k,p in preds.items()}
    for size in (32,128,512,2048):
        metrics[f'budget_{size}']=np.mean([v for k,v in metrics.items()
                                          if k.startswith(f'fixed_gold_{size}_')],axis=0)
    prefs=json.loads((ROOT/'stopping.json').read_text())['configs']
    histories={}
    for name,p in prefs.items():
        out,cost=policy(preds[p['method']],vote,p['t1'],p['t2'])
        histories[name]=(out,cost)
    matrix=[]
    for n,a in metrics.items():
        matrix.append(dict(method=n,accuracy=a[:,0].mean(),robust=a[:,1].mean(),
                           consistent=a[:,3].mean(),ensemble=a[:,4].mean()))
    export('replica_scores.csv',matrix)
    np.savez_compressed(ROOT/'replica_outputs.npz',y=y,**preds)
    comp=[]
    ds=[]
    for arm in ['fixed_aligned','aligned','fixed_self_scores']:
        for control in ['raw','centered','labels','self_scores','fixed_labels','fixed_self_scores',
                        'fixed_teacher_scores','fixed_self_aligned','budget_128','budget_512','budget_2048']:
            if arm==control:
                continue
            for j in (0,1):
                comp.append((arm,control,('accuracy','robust')[j]))
                ds.append(metrics[arm][:,j]-metrics[control][:,j])
    for n,(out,cost) in histories.items():
        comp.append((n,'four_calls','accuracy'))
        ds.append((out==y[:,None]).mean(1)-(vote==y))
    delta=np.array(ds,dtype='f').T
    low,high=bootstrap(delta)
    diffs=[dict(method=m,control=k,metric=name,difference=delta[:,j].mean(dtype=float),
                low=low[j],high=high[j]) for j,(m,k,name) in enumerate(comp)]
    export('replica_ci.csv',diffs)
    usage=[dict(method=n,calls=c.mean(),accuracy=(p==y[:,None]).mean(),
                agreement=(p==vote[:,None]).mean()) for n,(p,c) in histories.items()]
    export('replica_routes.csv',usage)
    print('n',len(rows),'four_calls',(vote==y).mean())
    for r in matrix:
        if r['method'] in ('raw','aligned','centered','labels','fixed_aligned','fixed_labels',
                            'fixed_self_scores','budget_512','budget_2048'):
            print(r['method'],round(r['accuracy']*100,3),round(r['robust']*100,3))
    for j,r in enumerate(diffs):
        if (r['method']=='fixed_aligned' and r['control'] in ('centered','fixed_labels','fixed_self_scores')) or r['method']=='aligned_2':
            print(comp[j],np.round([r['difference'],low[j],high[j]],4))
    for r in usage:
        if r['method'].endswith('_2'):
            print(r['method'],r['calls'],r['accuracy'])
    bytask=[]
    for s in meta['subjects']:
        idx=np.array([r['task']==s for r in rows])
        for name,val in metrics.items():
            bytask.append(dict(subject=s,method=name,n=idx.sum(),
                               accuracy=val[idx,0].mean(),robust=val[idx,1].mean()))
    export('replica_subjects.csv',bytask)
    save(ROOT/'replica_summary.json',dict(n=len(y),four=float((vote==y).mean()),
         original=digest(ROOT/'replica_lock.json')))


if __name__=='__main__':
    main()
