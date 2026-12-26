"""Deploy a single training draw without a teacher, dataset, label key or test calibration."""
import argparse
import numpy as np

from items import prompt,save,sha
from features import js,apply,OUT,ROOT


def export():
    weights={}
    for k,head in [('sst2','old'),('qqp','proposed')]:
        with np.load(OUT/(k+'_fits.npz')) as w:
            weights[k]=w[head][:,0].astype('f')
    with open('student.npz','xb') as f:
        np.savez(f,**weights)
    print('Saved',sha('student.npz'))


def score(h,keys):
    scores=np.zeros(len(keys))
    with np.load('student.npz') as w:
        for task,method in [('sst2','last_diff'),('qqp','stack_mean')]:
            m=keys==task
            if m.any():
                scores[m]=apply(h[m].astype('d'),method,w[task])
    return scores


def check(net,tok):
    import time
    from capture import extract
    examples=js(ROOT/'confirm.json')
    with np.load(OUT/'confirmation_scores.npz') as a:
        group=a['group']
        ids=np.flatnonzero(~a['calibration'])
        scores=a['fixed_task_rule'][:,0]
    tasks=np.where(np.isin(group,['amazon','yelp','dynasent']),'sst2','qqp')
    with np.load(ROOT/'confirm_student.npz') as a:
        all_pred=score(a['h'],tasks)
    assert np.array_equal(scores>0,all_pred>0)
    rng=np.random.default_rng(796)
    sel=np.concatenate([rng.choice(ids[group[ids]==g],32,replace=False) for g in np.unique(group)])
    queries=[s for i in sel for s in examples[i]['prompts']]
    extract(net,tok,queries[:16])
    times=[]
    for _ in range(2):
        t=time.perf_counter()
        h,_=extract(net,tok,queries)
        live=score(h,tasks[sel])
        times.append(time.perf_counter()-t)
    info=dict(draw=0,n=len(sel),all_cached=len(tasks),seconds=times,
        changes=int(((live>0)!=(scores[sel]>0)).sum()),max_drift=float(abs(live-scores[sel]).max()),
        ix=sel.tolist(),live=live.tolist(),sha=sha('student.npz'))
    save(OUT/'live.json',info)
    print('Live student validation',len(sel),times,'changed',info['changes'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--review')
    g.add_argument('--sentences',nargs=2)
    g.add_argument('--questions',nargs=2)
    g.add_argument('--export',action='store_true')
    args=parser.parse_args()
    from capture import extract,load_model
    net,tok=load_model('student')
    if args.export:
        export()
        check(net,tok)
    else:
        items=[args.review] if args.review else (args.sentences or args.questions)
        key='sst2' if args.review else 'qqp'
        texts=[' '.join(s.split()) for s in items]
        if any(not s or '<|' in s or '|>' in s for s in texts):
            parser.error('Supply nonempty text without control tokens.')
        queries=[prompt(texts,key,'test' if args.questions else 'transfer',u) for u in (0,1)]
        from items import encode
        if max(len(encode(tok,s)) for s in queries)>160:
            parser.error('This experiment supports prompts up to 160 tokens.')
        h,_=extract(net,tok,queries)
        result=score(h,np.array([key]))[0]>0
        print(('positive' if result else 'negative') if args.review else
              ('same meaning' if result else 'different meaning'))
