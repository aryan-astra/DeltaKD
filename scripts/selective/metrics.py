"""Paired statistics, frozen comparisons and explicitly separate calibration diagnostics."""
import csv
import json
from pathlib import Path
import numpy as np

from items import ROOT,save,sha

OUT=ROOT/'analysis'
ARMS=('labels','self','outputs','dense','gate_only','shuffled','hybrid','self_only')
SEEDS=(17,42,73)
MODES=('raw','binary','centered','two_prompts')
TOKENS=np.asarray([2753,9454])
METRICS=('accuracy','both','flip','wrong_both','other_token')


def js(file):
    return json.loads(file.read_text())


def write(name,rows):
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bootstrap(diff,groups):
    # Stratify by source and draw item IDs once for the full paired comparison.
    rng=np.random.default_rng(2026)
    result=np.zeros((10000,diff.shape[1]),dtype='f')
    for group in np.unique(groups):
        z=diff[groups==group].astype('f')
        n=len(z)
        for k in range(0,10000,250):
            samples=rng.integers(n,size=(250,n))
            count=np.bincount((np.arange(250)[:,None]*n+samples).ravel(),
                              minlength=n*250).reshape(250,n)
            result[k:k+250]+=count.astype('f')@z
    return np.quantile(result/len(diff),[.025,.975],axis=0)


def load(split,method):
    if method in ('student','teacher'):
        paths=[ROOT/(split+'_'+method+'.npz')]
        assert sha(paths[0])==js(paths[0].with_suffix('.json'))['output']
    else:
        paths=[]
        for seed in SEEDS:
            tag=f'{method}-{seed}'
            path=ROOT/'outputs'/(tag+'_'+split+'.npz')
            checked=js(ROOT/'outputs'/(tag+'.json'))
            assert checked[split]['sha']==sha(path)
            assert checked['weights']==sha(ROOT/'fits'/tag/'adapter_model.safetensors')
            paths.append(path)
    results=[]
    for p in paths:
        with np.load(p) as d:
            results.append((d['best'],d['logits'][:,:,1]-d['logits'][:,:,0]))
    return [np.stack(v).astype('d') for v in zip(*results)]


def predict(best,score,groups,fold):
    raw=np.where(best==TOKENS[0],0,np.where(best==TOKENS[1],1,-1))
    calibrated=np.empty_like(score)
    for g in np.unique(groups):
        for f in range(5):
            val=(groups==g)&(fold==f)
            ref=(groups==g)&(fold!=f)
            assert not (ref&val).any()
            calibrated[:,val]=score[:,val]-score[:,ref].mean(1,keepdims=True)
    decision=calibrated[:,:,0]>calibrated[:,:,1]
    return dict(raw=raw,binary=(score>0).astype(int),centered=(calibrated>0).astype(int),
                two_prompts=np.stack([decision,~decision],-1).astype(int))


def measures(choice,gold):
    correct=choice==gold[None]
    legal=choice>=0
    return np.stack((correct.mean(-1),correct.all(-1),
                     legal.all(-1)&(choice[:,:,0]!=choice[:,:,1]),
                     (~correct).all(-1),(~legal).mean(-1)),-1)


def split_scores(part,rows,seed_rows,diffs):
    data=js(ROOT/(part+'.json'))
    groups=np.array([row['task'] for row in data])
    y=np.array([row['y'] for row in data])
    fold=np.random.default_rng(5301).permutation(len(y))%5
    vals={}
    outputs=dict(group=groups,labels=y,fold=fold)
    for method in ('student','teacher',*ARMS):
        best,l=load(part,method)
        assert np.isfinite(l).all()
        for mode,choice in predict(best,l,groups,fold).items():
            outputs[method+'_'+mode]=choice.astype('i1')
            m=measures(choice,y)
            vals[mode,method]=m.mean(0)
            for seed,z in zip((0,) if m.shape[0]==1 else SEEDS,m):
                seed_rows.append(dict(split=part,mode=mode,method=method,seed=seed,
                                      **dict(zip(METRICS,z.mean(0)))))
            for task in ['all',*np.unique(groups)]:
                mask=(groups==task) if task!='all' else np.ones(len(y),bool)
                rows.append(dict(split=part,task=task,n=int(mask.sum()),mode=mode,method=method,
                                 **dict(zip(METRICS,vals[mode,method][mask].mean(0)))))
    np.savez_compressed(OUT/(part+'_decisions.npz'),**outputs)
    comparisons=[]
    for mode in MODES:
        for control in ['student','teacher',*ARMS]:
            if control!='hybrid':
                comparisons.append((mode,'hybrid',mode,control))
        for method in ('labels','self','dense','self_only','teacher'):
            comparisons.append((mode,method,mode,'student'))
    for method in ('student','teacher','hybrid','self','labels'):
        for mode in ('centered','two_prompts'):
            comparisons.append((mode,method,'binary',method))
    specs=[(*c,k) for c in comparisons for k in (0,1)]
    delta=np.stack([vals[a,m][:,k]-vals[b,c][:,k] for a,m,b,c,k in specs],axis=1)
    lo,hi=bootstrap(delta,groups)
    for j,(a,m,b,c,k) in enumerate(specs):
        diffs.append(dict(split=part,mode=a,method=m,control_mode=b,control=c,metric=METRICS[k],
                          delta=delta[:,j].mean(),low=lo[j],high=hi[j],
                          wins=int((delta[:,j]>1e-9).sum()),losses=int((delta[:,j]<-1e-9).sum())))
    print(part,'raw accuracy / both, centered both, two prompts',flush=True)
    for method in ['student','teacher',*ARMS]:
        print(method,np.round(100*np.r_[vals['raw',method].mean(0)[:2],
                     vals['centered',method][:,1].mean(),vals['two_prompts',method][:,1].mean()],2))

def main():
    checks=js(ROOT/'outputs'/'checks.json')
    assert checks['lock']==sha(ROOT/'lock.json') and checks['adapters']==24
    OUT.mkdir(exist_ok=True)
    rows=[]
    by_seed=[]
    diffs=[]
    for part in ['test','transfer']:
        split_scores(part,rows,by_seed,diffs)
    write('metrics.csv',rows)
    write('seeds.csv',by_seed)
    write('contrasts.csv',diffs)
    decide={}
    controls=('labels','self','dense','outputs','gate_only','shuffled')
    for part in ('test','transfer'):
        rows=[r for r in diffs if r['split']==part and r['mode']=='raw' and r['control_mode']=='raw'
              and r['metric']=='both' and r['method']=='hybrid' and r['control'] in controls]
        assert len(rows)==len(controls)
        decide[part]=dict(passed=all(r['low']>0 for r in rows),comparisons=rows)
    save(OUT/'decision.json',decide)


if __name__=='__main__':
    main()
