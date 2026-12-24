"""Grade settings selected on ARC validation, paired over whole test questions."""
import json
import numpy as np

from data import ROOT, digest
from grade import bootstrap, export, outcomes
from learn import features
from matched import SEEDS, NAMES
from signals import labels, adjust

METRICS=('accuracy','robust','initial','consistent','ensemble')


def main():
    lock=json.loads((ROOT/'matched_lock.json').read_text())
    assert lock['model']==digest(ROOT/'matched.npz')
    assert lock['plan']==digest(ROOT/'story_plan.json')
    assert lock['source']==digest(ROOT/'lock.json')
    assert json.loads((ROOT/'story_plan.json').read_text())['inputs']==digest(ROOT/'story.json')
    with np.load(ROOT/'matched.npz') as m:
        assert tuple(m['names'])==NAMES and tuple(m['seeds'])==SEEDS
        w,b=m['w'],m['b']
        ids=np.array([m['best'],m['standard']])
        grid=m['settings']
    with np.load(ROOT/'model.npz') as m:
        offsets=m['b'][:,-1]
    stats=[]
    seeds=[]
    contrasts=[]
    for split in ('test','replica','story'):
        x,raw=features(split)
        y=labels(split)
        p=x@w-np.stack([np.roll(b,r,axis=0) for r in range(4)])
        assert np.all(np.isfinite(p))
        output=ROOT/(split+'_matched_scores.npz')
        with output.open('xb') as f:
            np.savez_compressed(f,p=p,y=y,methods=NAMES,seeds=SEEDS,grids=['best','standard'])
        arr=np.stack([outcomes(a,y) for a in p.transpose(3,0,1,2)])
        arr=arr.reshape(len(SEEDS),2,len(NAMES),len(y),len(METRICS))
        base=outcomes(adjust(raw,offsets),y)
        info=dict(split=split,n=len(y))
        for name,z in [('centered',base),('raw',outcomes(raw,y))]:
            stats.append(dict(**info,grid='control',method=name,gamma='',ridge='',free_letter='',
                              **dict(zip(METRICS,z.mean(0)))))
        print(split,'centered acc, robust, four calls',np.round(100*base.mean(0)[[0,1,4]],3))
        for j,kind in enumerate(('best','standard')):
            means=dict(zip(NAMES,arr[:,j].mean(0)))
            means['centered']=base
            for i,name in enumerate(NAMES):
                choice=ids[j,i]
                gamma,ridge=grid[choice//2]
                row=dict(**info,grid=kind,method=name,gamma=gamma,ridge=ridge,
                         free_letter=bool(choice%2))
                stats.append(dict(**row,**dict(zip(METRICS,means[name].mean(0)))))
                for seed,val in zip(SEEDS,arr[:,j,i]):
                    seeds.append(dict(**row,seed=seed,**dict(zip(METRICS,val.mean(0)))))
            print(kind,'acc,robust',[(k,*np.round(100*means[k].mean(0)[:2],3).tolist()) for k in NAMES])
            pairs=[(a,c,k) for a in ['self_scores','aligned','labels']
                   for c in [*NAMES,'centered'] if a!=c for k in (0,1)]
            delta=np.column_stack([means[a][:,k]-means[c][:,k] for a,c,k in pairs]).astype('f')
            lo,hi=bootstrap(delta)
            for i,(a,c,k) in enumerate(pairs):
                diff=delta[:,i].mean(dtype='d')
                contrasts.append(dict(**info,grid=kind,method=a,control=c,metric=METRICS[k],
                                      difference=diff,low=lo[i],high=hi[i]))
                if j==0 and a=='self_scores' and k==0:
                    print(a,'minus',c,np.round(100*np.array([diff,lo[i],hi[i]]),3))
    export('matched_summary.csv',stats)
    export('matched_seeds.csv',seeds)
    export('matched_ci.csv',contrasts)


if __name__=='__main__':
    main()
