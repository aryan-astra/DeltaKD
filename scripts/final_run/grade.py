"""Grade locked predictions with paired intervals and entity-aware resampling."""
import csv
import numpy as np
from scipy.stats import rankdata
from scipy.special import expit

from fetch import ROOT
from items import sha,save
from sample import MAIN
from prefix import read


def write(name,rows):
    with (ROOT/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def intervals(delta,group,y,entity):
    rng=np.random.default_rng(280741)
    out=np.zeros((10000,delta.shape[-1]))
    if np.all(group=='parade'):
        units,ix=np.unique(entity,return_inverse=True)
        counts=np.bincount(ix)
        agg=np.zeros((len(units),delta.shape[-1]))
        np.add.at(agg,ix,delta)
        for i in range(0,len(out),250):
            b=rng.multinomial(len(units),np.full(len(units),1/len(units)),size=250)
            out[i:i+250]=(b@agg)/(b@counts)[:,None]
    else:
        for g in np.unique(group):
            for label in (0,1):
                v=delta[(group==g)&(y==label)]
                n=len(v)
                assert n==400
                for i in range(0,len(out),250):
                    weights=rng.multinomial(n,np.full(n,1/n),size=250)
                    out[i:i+250]+=weights@v/len(y)
    return np.quantile(out,[.025,.975],axis=0)


def main():
    for path in ('locked','manifest'):
        assert all(sha(p)==v for p,v in read(ROOT/(path+'.json')).items())
    assert sha(ROOT/'export.npy')==read(ROOT/'live.json')['digest']
    winner=read(ROOT/'selection.json')['winner']
    rows=read(ROOT/'test.json')
    groups=np.array([r['domain'] for r in rows])
    entity=np.array([r.get('entity','') for r in rows])
    with np.load(ROOT/'predictions.npz') as f:
        scores=dict(f)
    scores['export']=np.load(ROOT/'export.npy')
    y=np.array(read(ROOT/'key.json'))
    assert len(y)==len(rows) and np.isin(y,[0,1]).all()
    assert all(np.isfinite(v).all() and v.shape==y.shape for v in scores.values())
    hit={k:((v>0)==y).astype('d') for k,v in scores.items()}
    pairs=[('features',k) for k in ('scores','shuffle','labels','previous','teacher')]
    pairs+=[('scores','labels'),('labels','frozen_labels'),('scores','frozen_scores')]
    pairs+=[(winner,k) for k in ('previous','frozen_labels','frozen_scores','teacher','student')]
    pairs+=[('export',k) for k in ('previous','teacher',winner)]
    pairs=list(dict.fromkeys(pairs))
    records=[]
    tests=[]
    detail=[]
    for i,r in enumerate(rows):
        detail.append(dict(domain=r['domain'],idx=r['idx'],gold=y[i],
                           **{k:int(v[i]>0) for k,v in scores.items()}))
    for group in ('core',*MAIN,'parade'):
        mask=np.isin(groups,MAIN) if group=='core' else groups==group
        positive=y[mask]==1
        n=int(mask.sum())
        p=int(positive.sum())
        if group!='parade':
            assert n==2*p
        for name,a in scores.items():
            u=a[mask]
            tp=int(((u>0)&positive).sum())
            tn=int(((u<=0)&~positive).sum())
            auc=(rankdata(u)[positive].sum()-p*(p+1)/2)/(p*(n-p))
            records.append(dict(group=group,model=name,n=n,correct=tp+tn,accuracy=(tp+tn)/n,
                       balanced=.5*(tp/p+tn/(n-p)),auc=auc,f1=2*tp/(p+(u>0).sum()),
                       tp=tp,tn=tn,fp=n-p-tn,fn=p-tp))
        delta=np.stack([(hit[k]-hit[c])[mask] for k,c in pairs],axis=1)
        low,high=intervals(delta,groups[mask],y[mask],entity[mask])
        for j,(k,c) in enumerate(pairs):
            a=delta[:,j]
            tests.append(dict(group=group,model=k,control=c,gain=a.mean(),
                         low=low[j],high=high[j],won=int((a>0).sum()),lost=int((a<0).sum())))
        print(group,n,' '.join(f'{k} {v[mask].mean()*100:.3f}' for k,v in hit.items()))
    write('classification.csv',records)
    write('contrasts.csv',tests)
    write('decisions.csv',detail)
    primary={(r['model'],r['control']):r for r in tests if r['group']=='core'}
    for (k,c),r in primary.items():
        print(k,c,np.round([r[v]*100 for v in ('gain','low','high')],3))
    verdict=dict(winner=winner,primary=bool(primary['features','scores']['low']>0),
             distinct=all(primary['features',k]['low']>0 for k in ['scores','labels','shuffle']),
             practical=bool(primary[winner,'previous']['low']>0),
             independent_entities=len(set(entity[groups=='parade'])),
             lock=sha(ROOT/'locked.json'))
    save(ROOT/'verdict.json',verdict)
    print(verdict)


if __name__=='__main__':
    main()
