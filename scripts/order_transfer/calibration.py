"""Exploratory position-only controls. Never fit on the scored question or its label."""
import json
import numpy as np

from data import ROOT
from grade import export, bootstrap, outcomes
from matched import SEEDS
from signals import bias, adjust, labels, load


def rotate(z, sign):
    return np.stack([np.roll(z[:,r],sign*r,axis=1) for r in range(4)],axis=1)


def mapping(z):
    # A full affine 4x4 calibration. Predict the mean of the four orders
    # using only four letter scores in physical order and a constant.
    y=np.repeat(z.mean(1,keepdims=True),4,1)
    physical=rotate(z,-1).reshape(-1,4).astype('d')
    a=np.column_stack((physical,np.ones(len(physical))))
    return np.linalg.lstsq(a,rotate(y,-1).reshape(-1,4),rcond=1e-5)[0]


def apply(z,m):
    return rotate(rotate(z,-1)@m[:4]+m[4],1)


def main():
    _,train=load('train')
    sub=[train[np.random.default_rng(seed).permutation(len(train))[:512]] for seed in SEEDS]
    stats=[]
    comparisons=[]
    slices=[]
    for split in ('test','replica','story'):
        _,x=load(split)
        rows=json.loads((ROOT/(split+'.json')).read_text())
        y=labels(split)
        with np.load(ROOT/(split+'_matched_scores.npz')) as z:
            assert np.array_equal(z['y'],y)
            p=z['p'].reshape(len(y),4,4,len(SEEDS),2,4)
            self_p=p[:,:,:,:,0,2]
            aligned_p=p[:,:,:,:,0,0]
        pred={'self_scores':self_p,'aligned':aligned_p,
              'bias_512':np.stack([adjust(x,bias(t)) for t in sub],axis=-1),
              'affine_512':np.stack([apply(x,mapping(t)) for t in sub],axis=-1)}
        fold=np.random.default_rng(5831).permutation(len(x))%5
        task=np.array([r['task'] for r in rows])
        # Diagnostic only. These arms see unlabeled samples of the target task.
        # Correct both baseline and fitted heads with the identical protocol.
        for name,src in [('bias',x[...,None]),('self',self_p),('aligned',aligned_p)]:
            corr=np.zeros_like(src)
            if name=='bias':
                full=np.zeros_like(src,dtype='d')
            for t in np.unique(task):
                for f in range(5):
                    train_mask=(task==t)&(fold!=f)
                    eval_mask=(task==t)&(fold==f)
                    assert train_mask.any() and not np.any(train_mask & eval_mask)
                    corr[eval_mask]=adjust(src[eval_mask],bias(src[train_mask]))
                    if name=='bias':
                        full[eval_mask, ...,0]=apply(x[eval_mask],mapping(x[train_mask]))
            pred[name+'_target']=corr
        pred['affine_target']=full
        vals={}
        for name,z in pred.items():
            assert np.isfinite(z).all()
            vals[name]=np.mean([outcomes(a,y) for a in z.transpose(3,0,1,2)],axis=0)
            acc,rob=vals[name].mean(0)[:2]
            stats.append(dict(split=split,n=len(y),method=name,accuracy=acc,robust=rob))
            for t in np.unique(task):
                v=vals[name][task==t]
                slices.append(dict(split=split,task=t,n=len(v),method=name,
                                   accuracy=v[:,0].mean(),robust=v[:,1].mean()))
            print(split,name,np.round(100*np.array([acc,rob]),3))
        pairs=[(a,b,k) for a in ('self_scores','aligned','self_target','aligned_target')
               for b in ('bias_512','affine_512','bias_target','affine_target') for k in (0,1)]
        d=np.column_stack([vals[a][:,k]-vals[b][:,k] for a,b,k in pairs]).astype('f')
        low,high=bootstrap(d)
        for i,(a,b,k) in enumerate(pairs):
            comparisons.append(dict(split=split,method=a,control=b,metric=['accuracy','robust'][k],
                                    difference=d[:,i].mean(dtype='d'),low=low[i],high=high[i]))
        with (ROOT/(split+'_calibration.npz')).open('xb') as f:
            np.savez_compressed(f,y=y,fold=fold,**{name:z for name,z in pred.items()
                                                   if name not in ('self_scores','aligned')})
    export('calibration.csv',stats)
    export('calibration_ci.csv',comparisons)
    export('calibration_tasks.csv',slices)


if __name__=='__main__':
    main()
