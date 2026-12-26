"""Fit on training, choose on development, and lock the scorer before opening holdout keys."""
import datetime
import numpy as np
from features import (ROOT,OUT,TASKS,MAIN,FEATURES,ARMS,js,write,read,fit,folds,
                      draw,apply,compress)
from items import save,sha


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'lock.json').exists()
    data={p:js(ROOT/(p+'.json')) for p in ('train','dev')}
    train,dev=data['train'],data['dev']
    s,l=read('train','student')
    t,m=read('train','teacher')
    v,_=read('dev','student')
    files={}
    results=[]
    models={}
    for i,task in enumerate(TASKS):
        a=np.array([r['task']==task for r in train])
        b=np.array([r['task']==task for r in dev])
        assert a.sum()==256 and b.sum()==64
        y=np.array([r['y'][0] for r in train])[a]
        truth=np.array([r['y'][0] for r in dev])[b]
        idx=draw(1737+i,len(y))
        models[task]={}
        np.save(OUT/(task+'_draws.npy'),idx)
        for config in FEATURES:
            sx,mu,sc=folds(s[a],config)
            tx=folds(t[a],config)[0]
            coefs=fit(sx,tx,m[a],y,idx,1737+i)
            for arm,weights in coefs.items():
                w=compress(sx.T@weights,mu,sc)
                values=apply(v[b],config,w)
                assert np.isfinite(values).all()
                models[task][arm,config]=w
                results.append(dict(task=task,arm=arm,features=config,
                                    dev_accuracy=((values>0)==truth[:,None]).mean()))
            print('fitted',task,config,flush=True)
    write('development.csv',results)
    def key(pair):
        return np.mean([r['dev_accuracy'] for r in results
                       if (r['arm'],r['features'])==pair])
    top={name:max([(name,c) for c in FEATURES],key=key) for name in ARMS}
    winner=max([top[k] for k in MAIN],key=key)
    for k,pair in top.items():
        print(pair,round(100*key(pair),3))
    chosen={**top,'proposed':winner,'old':('aligned','last_diff'),
            'old_score':('score','last_diff'),'old_student':('student','last_diff')}
    chosen.update({'matched_'+k:(k,winner[1]) for k in ARMS})
    if winner[0]=='orthogonal':
        shuffled='matched_random_orthogonal'
    elif winner[0]=='residual':
        shuffled='matched_random_residual'
    else:
        shuffled='matched_random'
    for i,task in enumerate(TASKS):
        weights={name:models[task][p] for name,p in chosen.items()}
        a=np.array([r['task']==task for r in train])
        for role,vals in [('teacher',m),('student',l)]:
            weights[role+'_offset']=(vals[a,0]-vals[a,1]).mean()
        np.savez(OUT/(task+'_fits.npz'),**weights)
    for p in ['PLAN.md','capture.py','fresh.py','features.py','train.py',
              'results/train.json','results/dev.json','results/manifest.json',
              'results/v2/development.csv','results/v2/sst2_fits.npz','results/v2/qqp_fits.npz']:
        files[p]=sha(p)
    lock=dict(selected=winner,methods=chosen,files=files,shuffle=shuffled,
              timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(OUT/'lock.json',lock)
    print('FROZEN',winner,sha(OUT/'lock.json'))


if __name__=='__main__':
    main()
