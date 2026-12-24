"""Explore a low-label teacher map of paired changes with student-only inference."""
import hashlib
import json
import numpy as np
from items import ROOT,sha,save
from metrics import js,bootstrap,write,OUT

TASKS={'sst2':('sst2','sentiment'),'qqp':('qqp','labeled_final','mrpc')}
METHODS=('student','self','teacher_margin','scrambled','aligned','margin')
RIDGE=.5


def features(split,role):
    p=ROOT/(split+'_'+role+'.npz')
    assert js(p.with_suffix('.json'))['output']==sha(p)
    with np.load(p) as z:
        feat=z['features'].astype('d')
        raw=z['logits'].astype('d')
    margin=raw[:,:,1]-raw[:,:,0]
    return feat[:,0]-feat[:,1],margin[:,:1]-margin[:,1:]


def standard(a):
    mu=a.mean(0)
    sd=np.sqrt(np.square(a-mu).sum(1).mean())
    assert sd>1e-9
    return (a-mu)/sd,mu,sd


def fit_weights(x,teacher,margin,y,seed):
    # No intercept after centering on all 256 training inputs. The sampling
    # scheme balances the binary population. Only the indexed labels enter fit.
    s,mu,sd=standard(x)
    t=standard(teacher)[0]
    p=standard(margin)[0]
    k=s@s.T
    inv=np.linalg.inv(k+RIDGE*np.eye(len(x)))
    order=np.random.default_rng(seed).permutation(len(y))
    shifted=t.copy()
    shifted[order]=t[np.roll(order,1)]
    banks=dict(student=None,self=s,teacher_margin=p,scrambled=shifted,aligned=t)
    packed={}
    for method,bank in banks.items():
        if bank is None:
            basis=s.T
        else:
            v=inv@bank
            basis=s.T@(v@v.T)@k
        gram=s@basis
        for size in (32,256):
            columns=[]
            for draw in range(20 if size==32 else 1):
                ix=np.random.default_rng(seed+100+draw).permutation(len(x))[:size]
                A=gram[np.ix_(ix,ix)]+RIDGE*np.eye(size)
                alpha=np.linalg.solve(A,2*y[ix].astype('d')-1)
                w=(basis[:,ix]@alpha)/sd
                columns.append(np.r_[w,-mu@w])
                np.testing.assert_allclose(x@w-mu@w,gram[:,ix]@alpha,atol=1e-8)
                packed[f'labels_{size}_{draw}']=ix
            packed[f'{method}_{size}']=np.stack(columns)
    return packed


def main():
    assert sha('LOW_LABEL.md')==open('lowplan.log').read().split()[0]
    OUT.mkdir(exist_ok=True)
    training=js(ROOT/'train.json')
    x,l=features('train','student')
    z,t=features('train','teacher')
    y=np.array([r['y'][0] for r in training])
    fit={}
    for i,task in enumerate(TASKS):
        mask=np.array([r['task']==task for r in training])
        assert mask.sum()==256
        packed=fit_weights(x[mask],z[mask],t[mask],y[mask],1737+i)
        packed['offset']=l[mask].mean()
        np.savez(OUT/(task+'_heads.npz'),**packed)
        fit[task]=packed
    rows=[]
    contrasts=[]
    runs=[]
    decision={}
    for split in ('test','transfer'):
        data=js(ROOT/(split+'.json'))
        v,d=features(split,'student')
        gold=np.array([r['y'][0] for r in data])
        groups=np.array([r['task'] for r in data])
        scores=dict(y=gold,groups=groups)
        decision[split]=True
        for size in (32,256):
            values={}
            for name in METHODS:
                n=20 if size==32 else 1
                pred=np.full((n,len(v)),np.nan)
                for task,targets in TASKS.items():
                    mask=np.isin(groups,targets)
                    if name=='margin':
                        pred[:,mask]=d[mask].T-fit[task]['offset']
                    else:
                        w=fit[task][f'{name}_{size}']
                        pred[:,mask]=w[:,:-1]@v[mask].T+w[:,[-1]]
                assert np.isfinite(pred).all()
                scores[f'{name}_{size}']=pred
                hit=(pred>0)==gold[None]
                values[name]=hit.mean(0)
                for j,acc in enumerate(hit.mean(1)):
                    runs.append(dict(split=split,labels=size,method=name,draw=j,accuracy=acc))
                for task in ['all',*np.unique(groups)]:
                    mask=(groups==task) if task!='all' else np.ones(len(v),bool)
                    rows.append(dict(split=split,task=task,n=int(mask.sum()),labels_per_task=size,
                                     method=name,accuracy=values[name][mask].mean()))
            print(split,size,{k:round(a.mean()*100,2) for k,a in values.items()})
            controls=[k for k in METHODS if k!='aligned']
            delta=np.column_stack([values['aligned']-values[k] for k in controls])
            lo,hi=bootstrap(delta,groups)
            for j,k in enumerate(controls):
                contrasts.append(dict(split=split,labels=size,method='aligned',control=k,
                                      delta=delta[:,j].mean(),low=lo[j],high=hi[j]))
            if size==32:
                decision[split]=bool((lo>0).all())
        np.savez_compressed(OUT/(split+'_low_label.npz'),**scores)
    write('low_label.csv',rows)
    write('low_label_ci.csv',contrasts)
    write('low_label_draws.csv',runs)
    save(OUT/'low_label_decision.json',decision)


if __name__=='__main__':
    main()
