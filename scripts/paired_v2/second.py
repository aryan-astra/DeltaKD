"""Compare the locked task rule and reference models on the second holdout."""
import numpy as np
from grade import intervals
from features import js,OUT,ROOT,TASKS,SETS,write,read,apply
from items import sha,save

FAMILIES={'sentiment':'sst2','paraphrase':'qqp'}


def verify_lock():
    lock=js(OUT/'lock.json')
    assert lock['selected']==['aligned','stack_mean']
    for k,v in [*lock['files'].items(),*js(OUT/'confirm_lock.json').items()]:
        assert sha(k)==v
    return lock


def obtain():
    lock=verify_lock()
    rows=js(ROOT/'confirm.json')
    d=np.array([r['task'] for r in rows])
    cal=np.array([r['calibration'] for r in rows])
    s,l=read('confirm','student')
    _,m=read('confirm','teacher')
    fixed={name:np.zeros((len(d),20)) for name in ('task_rule','old','matched_labels',
          'matched_score','labels','score','student_margin','teacher_margin','shuffled','self')}
    for task in TASKS:
        idx=np.isin(d,SETS[task])
        with np.load(OUT/(task+'_fits.npz')) as w:
            sel=task=='sst2'
            for name,tag in dict(task_rule='old' if sel else 'proposed',
                    matched_labels='old_student' if sel else 'matched_student',
                    matched_score='old_score' if sel else 'matched_score',old='old',
                    labels='student',score='score',self='self',shuffled='random').items():
                fixed[name][idx]=apply(s[idx],lock['methods'][tag][1],w[tag])
            for role,u in [('student',l),('teacher',m)]:
                fixed[role+'_margin'][idx]=(u[idx,0]-u[idx,1]-w[role+'_offset'])[:,None]
    centered={k:v.copy() for k,v in fixed.items()}
    for group in np.unique(d):
        mask=d==group
        assert (mask&cal).sum()==128 and (mask&~cal).sum()==320
        for name,v in fixed.items():
            ref=v[mask&cal]
            centered[name][mask]=(v[mask]-ref.mean(0))/ref.std(0).clip(1e-9)
    for name,source in [('blend','task_rule'),('score_blend','matched_score')]:
        centered[name]=.5*(centered[source]+centered['student_margin'])
    return d,cal,dict(fixed=fixed,centered=centered)


def main():
    group,cal,modes=obtain()
    archive=dict(calibration=cal,group=group)
    for k,scores in modes.items():
        for method,p in scores.items():
            assert np.isfinite(p).all()
            archive[k+'_'+method]=p
    with (OUT/'confirmation_scores.npz').open('xb') as f:
        np.savez_compressed(f,**archive)
    truth=np.array(js(ROOT/'key.json'))
    groups=group[~cal]
    masks=dict(all=np.ones(len(groups),bool))
    masks.update({k:np.isin(groups,SETS[v]) for k,v in FAMILIES.items()})
    masks.update({k:groups==k for k in np.unique(groups)})
    table=[]
    contrasts=[]
    draws=[]
    for mode,scores in modes.items():
        hits={k:((p[~cal]>0)==truth[:,None]).astype('f') for k,p in scores.items()}
        for pop,mask in masks.items():
            assert mask.sum()==2*truth[mask].sum()
            for method,a in hits.items():
                z=a[mask].mean(0,dtype='d')
                table.append(dict(mode=mode,group=pop,n=int(mask.sum()),method=method,
                                   accuracy=z.mean(),low_draw=z.min(),high_draw=z.max()))
                for j,acc in enumerate(z):
                    draws.append(dict(mode=mode,group=pop,method=method,draw=j,accuracy=acc))
            pairs=[('task_rule',c) for c in hits if c!='task_rule']
            if mode=='centered':
                pairs.extend([('blend',c) for c in ('score_blend','student_margin','old','teacher_margin')])
            delta=np.stack([(hits[k]-hits[c])[mask] for k,c in pairs],axis=-1)
            (lo,hi),(a,b)=intervals(delta,groups[mask])
            for j,(k,c) in enumerate(pairs):
                dif=delta[:,:,j].mean(0,dtype='d')
                contrasts.append(dict(mode=mode,group=pop,n=int(mask.sum()),method=k,control=c,
                            delta=dif.mean(),low=lo[j],high=hi[j],item_low=a[j],item_high=b[j],
                            wins=int((dif>0).sum()),losses=int((dif<0).sum())))
            if mode=='fixed' or pop=='all':
                print(mode,pop,' '.join(f'{k} {100*hits[k][mask].mean():.2f}' for k in
                    ('task_rule','old','matched_score','score','student_margin','teacher_margin')),flush=True)
    write('confirm_results.csv',table)
    write('confirm_deltas.csv',contrasts)
    write('confirm_draws.csv',draws)
    key={r['control']:r for r in contrasts if r['method']=='task_rule' and
           r['group']=='all' and r['mode']=='fixed'}
    for c,r in key.items():
        print(c,np.round([r[k]*100 for k in ['delta','low','high']],3),r['wins'])
    tests=['matched_labels','matched_score','score','labels','student_margin','self']
    save(OUT/'verdict.json',dict(improvement=bool(key['old']['low']>0),
         incremental=all(key[k]['low']>0 for k in tests),controls=tests))


if __name__=='__main__':
    main()
