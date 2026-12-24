"""Post-hoc sensitivity. Use only the allowed training labels for leave-one-out tuning."""
import numpy as np
from low_label import standard,features
from metrics import OUT,ROOT,write,js

GRID=np.array([.001,.01,.1,.5,1.,5.,25.,125.])
CANDIDATES=['student','self','aligned','teacher_margin']


def fit(x,t,p,y,task):
    s,mean,sd=standard(x)
    k=s@s.T
    inv=np.linalg.inv(k+.5*np.eye(len(k)))
    banks=dict(student=None,self=s,aligned=standard(t)[0],teacher_margin=standard(p)[0])
    results={}
    with np.load(OUT/(task+'_heads.npz')) as f:
        subsets=[f[f'labels_32_{i}'] for i in range(20)]
    for name,bank in banks.items():
        basis=s.T
        if bank is not None:
            v=inv@bank
            basis=basis@(v@v.T)@k
        basis/=np.diag(s@basis).mean()
        gram=s@basis
        weights=[]
        chosen=[]
        for ix in subsets:
            label=2*y[ix]-1
            subset=gram[np.ix_(ix,ix)]
            r=np.linalg.inv(subset[None]+GRID[:,None,None]*np.eye(len(ix))[None])
            alpha=r@label
            loo_error=alpha/r.diagonal(axis1=1,axis2=2)
            q=np.square(loo_error).mean(1).argmin()
            chosen.append(GRID[q])
            w=basis[:,ix]@alpha[q]/sd
            weights.append(np.r_[w,-mean@w])
        results[name]=np.stack(weights)
        results[name+'_penalty']=np.array(chosen)
    return results


def cross_interval(delta,groups):
    """Resample prompts within each source and resample the twenty subset draws."""
    rng=np.random.default_rng(57252)
    total=np.zeros(10000)
    for step in range(0,len(total),200):
        sampled=rng.integers(20,size=(200,20))
        w=np.bincount((np.arange(200)[:,None]*20+sampled).ravel(),
                      minlength=4000).reshape(200,20)
        z=(w@delta)/20
        for group in np.unique(groups):
            v=z[:,groups==group]
            j=rng.integers(v.shape[1],size=v.shape)
            total[step:step+200]+=np.take_along_axis(v,j,axis=1).sum(1)/delta.shape[1]
    return np.quantile(total,[.025,.975])


def main():
    base=ROOT/'replication'
    with np.load(base/'external_student.npz') as z:
        h=z['features'].astype('d')
        v=h[:,0]-h[:,1]
    x,_=features('train','student')
    z,p=features('train','teacher')
    train=js(ROOT/'train.json')
    y=np.array([r['y'][0] for r in train])
    tasks=np.array([r['task'] for r in train])
    with np.load(OUT/'external_outputs.npz') as f:
        test=f['scored']
        target=f['labels']
        names=f['tasks'][test]
        stats={k:(f['frozen_'+k][:,test]>0)==target for k in CANDIDATES}
        raw=(f['frozen_margin'][:,test]>0)==target
    pred={k:np.full((20,len(target)),np.nan) for k in CANDIDATES}
    for task,group in [('sst2',['amazon','yelp']),('qqp',['qqp','labeled_final'])]:
        ix=tasks==task
        model=fit(x[ix],z[ix],p[ix],y[ix],task)
        np.savez(OUT/(task+'_sensitivity.npz'),**model)
        ix=np.isin(names,group)
        for method in CANDIDATES:
            w=model[method]
            pred[method][:,ix]=w[:,:-1]@v[test][ix].T+w[:,[-1]]
            assert np.isfinite(w).all()
    assert all(np.isfinite(m).all() for m in pred.values())
    np.savez_compressed(OUT/'tuned_external.npz',y=target,group=names,**pred)
    tuned={k:(a>0)==target for k,a in pred.items()}
    rows=[]
    for style,values in [('fixed',stats),('scaled_loo',tuned)]:
        values['margin']=np.repeat(raw,20,axis=0)
        for k in ('student','self','teacher_margin','margin'):
            delta=values['aligned'].astype('d')-values[k]
            low,high=cross_interval(delta,names)
            row=dict(model=style,control=k,aligned=values['aligned'].mean(),baseline=values[k].mean(),
                     difference=delta.mean(),low=low,high=high,
                     draw_wins=int((delta.mean(1)>0).sum()),draws=20)
            rows.append(row)
            print(style,k,np.round(np.array(list(row.values())[2:7])*100,3),row['draw_wins'])
    write('sensitivity.csv',rows)


if __name__=='__main__':
    main()
