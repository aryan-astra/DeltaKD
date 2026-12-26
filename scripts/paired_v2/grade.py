"""Pair all predictions by source item, training draw and method."""
import numpy as np
from features import ROOT,OUT,TASKS,SETS,js,write,apply,read
from items import save,sha


def intervals(d,domains):
    # d is item x paired draw x contrast. Bootstrap items within source.
    rng=np.random.default_rng(7793)
    boot=np.zeros((10000,d.shape[-1]),dtype='f')
    fixed=np.zeros_like(boot)
    for family in TASKS:
        members=np.isin(domains,SETS[family])
        if not members.any():
            continue
        w=rng.multinomial(20,[.05]*20,size=10000).astype('f')/20
        for domain in np.unique(domains[members]):
            group=d[domains==domain].astype('f')
            n=len(group)
            probabilities=np.full(n,1/n)
            for j in range(0,len(boot),500):
                counts=rng.multinomial(n,probabilities,size=500).astype('f')
                sums=(counts@group.reshape(n,-1)).reshape(500,20,-1)
                fixed[j:j+500]+=sums.mean(1)
                boot[j:j+500]+=(w[j:j+500,:,None]*sums).sum(1)
    return np.quantile(boot/len(d),[.025,.975],axis=0),np.quantile(
        fixed/len(d),[.025,.975],axis=0)


def main():
    lock=js(OUT/'lock.json')
    assert all(sha(p)==h for p,h in lock['files'].items())
    assert sha(ROOT/'holdout.json')==js(ROOT/'manifest.json')['inputs']
    assert sha(ROOT/'gold.json')==js(ROOT/'manifest.json')['key']
    rows=js(ROOT/'holdout.json')
    domain=np.array([r['task'] for r in rows])
    s,l=read('holdout','student')
    _,m=read('holdout','teacher')
    scores={k:np.full((len(rows),20),np.nan) for k in
            [*lock['methods'],'student_margin','teacher_margin']}
    for task in TASKS:
        mask=np.isin(domain,SETS[task])
        with np.load(OUT/(task+'_fits.npz')) as w:
            for name,(method,config) in lock['methods'].items():
                scores[name][mask]=apply(s[mask],config,w[name])
            for name,lm in [('teacher',m),('student',l)]:
                v=lm[mask,0]-lm[mask,1]-w[name+'_offset']
                scores[name+'_margin'][mask]=v[:,None]
    assert all(np.isfinite(a).all() for a in scores.values())
    with (OUT/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,domain=domain,**scores)
    y=np.array(js(ROOT/'gold.json'))
    hits={name:((v>0)==y[:,None]).astype('f') for name,v in scores.items()}
    groups={'all':np.ones(len(y),bool),
            **{k:np.isin(domain,v) for k,v in SETS.items()},
            **{k:domain==k for k in np.unique(domain) if k not in TASKS}}
    # Family 'qqp' and the QQP source are distinct.
    groups['question_pairs']=groups.pop('qqp')
    groups['qqp']=domain=='qqp'
    statistics=[]
    differences=[]
    bydraw=[]
    for group,mask in groups.items():
        n=int(mask.sum())
        assert y[mask].sum()*2==n
        for name,value in hits.items():
            acc=value[mask].mean(0,dtype='d')
            for i,v in enumerate(acc):
                bydraw.append(dict(group=group,method=name,draw=i,accuracy=v))
            statistics.append(dict(group=group,n=n,method=name,accuracy=acc.mean(),
                        positive=value[mask&(y==1)].mean(dtype='d'),
                        negative=value[mask&(y==0)].mean(dtype='d'),
                        min_draw=acc.min(),max_draw=acc.max()))
        controls=[k for k in hits if k!='proposed']
        d=np.stack([hits['proposed'][mask]-hits[k][mask] for k in controls],axis=-1)
        (low,high),(lo,hi)=intervals(d,domain[mask])
        for j,k in enumerate(controls):
            diff=d[:,:,j]
            differences.append(dict(group=group,n=n,control=k,delta=diff.mean(dtype='d'),
                  low=low[j],high=high[j],conditional_low=lo[j],conditional_high=hi[j],
                  wins=int((diff.mean(0)>0).sum()),losses=int((diff.mean(0)<0).sum())))
        print(group,n,{k:round(float(hits[k][mask].mean()*100),2) for k in
                    ('proposed','old','old_score','score','student','student_margin','teacher_margin')})
    write('results.csv',statistics)
    write('intervals.csv',differences)
    write('draws.csv',bydraw)
    d={r['control']:r for r in differences if r['group']=='all'}
    for ref in ('old','old_score','student','score','self','student_margin',
                'teacher_margin','matched_score','matched_student',lock['shuffle']):
        print(ref,np.round(np.array([d[ref][k] for k in ('delta','low','high')])*100,3))
    cutoff=['score','old_score','student','self','matched_score','matched_student',
            'matched_self','matched_score_label','student_margin',lock['shuffle']]
    save(OUT/'decisions.json',dict(lock=sha(OUT/'lock.json'),
        improved=bool(d['old']['low']>0),
        feature_advantage=all(d[k]['low']>0 for k in cutoff),
        controls=cutoff))


if __name__=='__main__':
    main()
