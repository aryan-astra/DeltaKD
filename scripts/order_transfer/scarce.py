"""Exploratory equal-example comparison with every transform refitted inside the subset."""
import numpy as np
from signals import adjust, bias, labels, load, normalize, solve, target
from learn import features, project
from grade import bootstrap, export, outcomes
from data import ROOT


def fit(x, logits, teacher, scores, gold):
    z, c, avg=project(teacher,scores)
    ys=np.stack([z*(.25+c[:,None]),avg,target(logits),np.eye(4,dtype='f')[gold]-.25],-1)
    g,b,sd=normalize(x)
    w=solve(g,ys,4.,.15)
    # Fold affine normalization into the readout for single-presentation use.
    linear=w/sd[:,None]
    return linear,b@linear


def main():
    x,logits=features('train')
    teacher,scores=load('train','teacher')
    gold=labels('train')
    names=['aligned','teacher_scores','self_scores','labels']
    sizes=[32,128,512]
    seeds=[17,42,73,101,432]
    models=[]
    for n in sizes:
        for seed in seeds:
            ix=np.random.default_rng(seed).permutation(len(x))[:n]
            models.append(fit(x[ix],logits[ix],teacher[ix],scores[ix],gold[ix]))
        print(n,'fitted',flush=True)
    w,b=map(np.column_stack,zip(*models))
    np.savez(ROOT/'scarce_models.npz',w=w,b=b,sizes=sizes,seeds=seeds,names=names)
    del x,teacher
    stats=[]
    summary=[]
    for split in ('test','replica'):
        v,d=features(split)
        y=labels(split)
        pred=v@w-np.stack([np.roll(b,r,axis=0) for r in range(4)])
        del v
        np.savez_compressed(ROOT/(split+'_scarce.npz'),scores=pred)
        vec=np.stack([outcomes(p,y) for p in pred.transpose(3,0,1,2)])
        arr=vec.reshape(len(sizes),len(seeds),len(names),len(y),-1)
        diff=[]
        comparisons=[]
        for j,n in enumerate(sizes):
            for i,seed in enumerate(seeds):
                for k,method in enumerate(names):
                    a=arr[j,i,k]
                    stats.append(dict(split=split,size=n,seed=seed,method=method,
                                      accuracy=a[:,0].mean(),robust=a[:,1].mean()))
            by_method=arr[j].mean(0)
            print(split,n,names,np.round(100*by_method.mean(1)[:,:2],2).tolist(),flush=True)
            for left,right in [(0,3),(0,1),(0,2),(1,3),(2,3)]:
                for h,metric in enumerate(['accuracy','robust']):
                    comparisons.append((n,names[left],names[right],metric))
                    diff.append((by_method[left]-by_method[right])[:,h])
        delta=np.array(diff,dtype='f').T
        low,high=bootstrap(delta)
        for j,(n,method,control,metric) in enumerate(comparisons):
            summary.append(dict(split=split,size=n,method=method,control=control,metric=metric,
                                difference=delta[:,j].mean(dtype='d'),low=low[j],high=high[j]))
    export('scarce.csv',stats)
    export('scarce_differences.csv',summary)


if __name__=='__main__':
    main()
