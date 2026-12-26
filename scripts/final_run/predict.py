"""Freeze all comparison scores before opening either set of evaluation keys."""
from pathlib import Path
import shutil
import numpy as np
import torch
from safetensors.torch import load_file

from adapter import attach,restore,Cached,score,readout
from prefix import read,SPLIT
from capture import load_model
from sample import MAIN
from items import sha,save
from fetch import ROOT


def get_data(split):
    with np.load(ROOT/(split+'_student.npz')) as z:
        x=z['states'].astype('d')
    with np.load(ROOT/(split+'_teacher.npz')) as z:
        l=z['logits'].astype('d')
    domain=np.array([r['domain'] for r in read(ROOT/(split+'.json'))])
    v=l[:,:,1]-l[:,:,0]
    return x,v[:,0]-v[:,1],domain


def baseline(head):
    x,t,g=get_data('train')
    u,b,d=get_data('test')
    y=np.array([2*r['y']-1 for r in read(ROOT/'train.json')])
    margin=x[:,-1,:]@head
    raw=u[:,-1,:]@head
    flat=u.reshape(len(u),-1)
    previous=np.empty(len(u))
    a=np.empty_like(x)
    z=np.empty_like(u)
    student=np.empty(len(u))
    teacher=np.empty(len(u))
    soft=np.empty(len(x))
    with np.load('projection.npz') as f:
        heads={group:f['one_'+group] for group in MAIN}
    for group in (*MAIN,'parade'):
        m=g==group if group in MAIN else np.ones(len(g),bool)
        ix=d==group
        w=heads[group] if group in MAIN else np.mean(list(heads.values()),axis=0)
        previous[ix]=flat[ix]@w[:-1]+w[-1]
        mu=x[m].mean(0)
        size=np.sqrt(np.square(x[m]-mu).sum(-1).mean(0))[:,None]*2
        if group in MAIN:
            a[m]=(x[m]-mu)/size
            soft[m]=(t[m]-t[m].mean())/t[m].std()
        z[ix]=(u[ix]-mu)/size
        student[ix]=raw[ix]-margin[m].mean()
        teacher[ix]=b[ix]-t[m].mean()
    a=a.reshape(len(x),-1)
    z=z.reshape(len(u),-1)
    targets=np.column_stack([y,soft])
    weights=np.linalg.solve(a.T@a+.5*np.eye(a.shape[1]),a.T@targets)
    np.save(ROOT/'frozen_heads.npy',weights)
    label_ridge,score_ridge=(z@weights).T
    return dict(previous=previous,frozen_labels=label_ridge,frozen_scores=score_ridge,
                teacher=teacher,student=student)


def main():
    torch.set_num_threads(2)
    selection=read(ROOT/'selection.json')
    assert all(sha(k)==v for k,v in selection['files'].items())
    assert all(sha(k)==v for k,v in read(ROOT/'manifest.json').items() if not k.endswith('/key.json'))
    for k in ['train','dev','reverse','test']:
        p=ROOT/(k+'_student.npz')
        assert read(p.with_suffix('.json'))['output']==sha(p)
    model,_=load_model('student')
    head=readout(model)
    result=baseline(head.cpu().numpy())
    params=attach(model.model)
    model.model.layers=model.model.layers[SPLIT:]
    dev=Cached('dev')
    test=Cached('test')
    for name,info in selection['models'].items():
        assert sha(info['checkpoint'])==info['digest']
        restore(params,load_file(info['checkpoint']))
        held=score(model.model,dev,head)
        saved=np.load(ROOT/f"{name}_{info['epoch']}_dev.npy")
        assert np.array_equal(held>0,saved>0)
        result[name]=score(model.model,test,head)
        print('Replayed',name,info['epoch'],flush=True)
    assert all(np.isfinite(v).all() and v.shape==(len(test.lengths),) for v in result.values())
    winner=selection['models'][selection['winner']]
    shutil.copyfile(winner['checkpoint'],'student.safetensors')
    assert sha('student.safetensors')==winner['digest']
    with (ROOT/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,**result)
    files=['student.safetensors','predict.py','grade.py','demo.py','check.py',
           ROOT/'selection.json',ROOT/'predictions.npz',ROOT/'frozen_heads.npy']
    save(ROOT/'locked.json',{str(k):sha(k) for k in files})
    print('Predictions locked',sha(ROOT/'locked.json'))


if __name__=='__main__':
    main()
