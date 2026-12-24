"""Replication on new items. Score frozen weights and verify the response-only reduction."""
import numpy as np
from low_label import features,standard
from metrics import ROOT,OUT,js,write,bootstrap
from items import save,sha

EXT=ROOT/'replication'
PAIRED=('student','self','teacher_margin','scrambled','aligned')
SIMPLE=('teacher_direct','student_direct','margin')
TASKS={'sst2':['amazon','yelp'],'qqp':['qqp','labeled_final']}


def map_margin(x,score):
    # Fit with no access to train answer keys. The orientation of the target
    # is provided by the fixed meanings of Yes and No in the two prompts.
    s,mu,sd=standard(x)
    d=standard(score)[0].ravel()
    a=np.linalg.solve(s@s.T+.5*np.eye(len(s)),d)
    w=s.T@a/sd
    np.testing.assert_allclose(s@(s.T@a),(x-mu)@w,atol=1e-8)
    return np.r_[w,-mu@w]


def build():
    x,s=features('train','student')
    _,t=features('train','teacher')
    tasks=np.array([r['task'] for r in js(ROOT/'train.json')])
    weights={}
    for k in TASKS:
        m=tasks==k
        weights[k+'_teacher']=map_margin(x[m],t[m])
        weights[k+'_student']=map_margin(x[m],s[m])
    np.savez(OUT/'direct.npz',**weights)
    return weights


def main():
    meta=js(EXT/'inputs.json')
    assert sha(EXT/'external.json')==meta['external.json']
    assert sha('EXTERNAL.md')==meta['plan'] and sha('external.py')==meta['script']
    assert sha(EXT/'external_student.npz')==js(EXT/'external_student.json')['output']
    data=js(EXT/'external.json')
    assert len(data)==len({r['uid'] for r in data})==3584
    tasks=np.array([r['task'] for r in data])
    score=np.array([r['role']=='scored' for r in data])
    assert all(r['y'] is None for r in data if r['role']=='calibration')
    with np.load(EXT/'external_student.npz') as z:
        h=z['features'].astype('d')
        lm=z['logits'].astype('d')
    delta=h[:,0]-h[:,1]
    margin=lm[:,:,1]-lm[:,:,0]
    direct=build()
    raw={k:np.full((20 if k in PAIRED else 1,len(data)),np.nan) for k in PAIRED+SIMPLE}
    for k,targets in TASKS.items():
        sel=np.isin(tasks,targets)
        path=OUT/(k+'_heads.npz')
        assert meta['weights'][k]==sha(path)
        with np.load(path) as z:
            for name in PAIRED:
                w=z[name+'_32']
                raw[name][:,sel]=w[:,:-1]@delta[sel].T+w[:,[-1]]
            raw['margin'][:,sel]=margin[sel,0]-margin[sel,1]-z['offset']
        for model in ['teacher','student']:
            w=direct[k+'_'+model]
            raw[model+'_direct'][:,sel]=delta[sel]@w[:-1]+w[-1]
    assert all(np.isfinite(v).all() for v in raw.values())
    cal={name:v.copy() for name,v in raw.items()}
    for t in np.unique(tasks):
        ix=tasks==t
        assert (ix&score).sum()==768 and (ix&~score).sum()==128
        for name,v in raw.items():
            cal[name][:,ix]-=v[:,ix&~score].mean(1,keepdims=True)
    y=np.array([r['y'][0] for r in data if r['role']=='scored'])
    group=tasks[score]
    masks={'all':np.ones(len(y),bool),'reviews':np.isin(group,TASKS['sst2']),
           'pairs':np.isin(group,TASKS['qqp']),**{g:group==g for g in np.unique(group)}}
    rows=[]
    ci=[]
    archive=dict(tasks=tasks,scored=score,labels=y)
    flips={}
    for mode,stats in [('frozen',raw),('recentered',cal)]:
        acc={}
        for name,mat in stats.items():
            archive[mode+'_'+name]=mat
            acc[name]=((mat[:,score]>0)==y[None]).mean(0)
        flips[mode]=int(((stats['teacher_direct']>0)!=(stats['teacher_margin']>0)).sum())
        for pop,mask in masks.items():
            for name,ok in acc.items():
                rows.append(dict(mode=mode,group=pop,n=int(mask.sum()),method=name,
                                 accuracy=ok[mask].mean()))
            print(mode,pop, np.round([acc[k][mask].mean()*100 for k in PAIRED+SIMPLE],2))
            pairs=[(a,b) for a in ['aligned','teacher_direct'] for b in PAIRED+SIMPLE if a!=b]
            delta=np.column_stack([(acc[a]-acc[b])[mask] for a,b in pairs])
            lo,hi=bootstrap(delta,group[mask])
            for j,(a,b) in enumerate(pairs):
                ci.append(dict(mode=mode,group=pop,method=a,control=b,difference=delta[:,j].mean(),
                               low=lo[j],high=hi[j]))
    print('Teacher only vs margin heads, changed choices',flips)
    save(OUT/'direct_check.json',flips)
    np.savez_compressed(OUT/'external_outputs.npz',**archive)
    write('replication.csv',rows)
    write('replication_ci.csv',ci)


if __name__=='__main__':
    main()
