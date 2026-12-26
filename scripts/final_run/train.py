"""Train the four prespecified arms. Only training and development labels are read."""
import csv
import time
import math

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

from capture import load_model
from adapter import (attach, batches, Cached, forward, gram, readout, restore, score, snapshot)
from items import sha,save
from fetch import ROOT
from prefix import read,SPLIT

SEED=281994
ARMS=('labels','scores','features','shuffle')


def teacher_signal(train):
    with np.load(ROOT/'train_teacher.npz') as a:
        l=a['logits'].astype('d')
        # Tap 25 precedes the final normalization and includes both instruction directions.
        h=a['h'][:,:,2].astype('f').mean(1)
    v=l[:,:,1]-l[:,:,0]
    d=v[:,0]-v[:,1]
    domain=np.array([r['domain'] for r in train])
    y=np.array([r['y'] for r in train])
    rng=np.random.default_rng(SEED)
    perm=np.arange(len(d))
    for g in np.unique(domain):
        m=domain==g
        d[m]=(d[m]-d[m].mean())/d[m].std()
        h[m]-=h[m].mean(0)
        for c in (0,1):
            ix=rng.permutation(np.flatnonzero(m & (y==c)))
            perm[ix]=np.roll(ix,1)
    assert (perm!=np.arange(len(perm))).all()
    assert np.array_equal(y[perm],y) and np.array_equal(domain[perm],domain)
    torchify=lambda z: torch.as_tensor(z,dtype=torch.float32,device='cuda')
    truth=torchify(y)
    soft=.75*truth+.25*torch.sigmoid(1.5*torchify(d))
    np.savez(ROOT/'targets.npz',teacher_z=d,shuffled=perm,soft=soft.cpu().numpy())
    return truth,soft,torchify(h),torchify(h[perm])


def train_arm(name,net,params,head,caches,dev,yval,signal):
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    target=signal[0] if name=='labels' else signal[1]
    vectors=signal[3] if name=='shuffle' else signal[2]
    optimizer=torch.optim.AdamW(params.values(),lr=.0002,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=64,growth_interval=500)
    step=0
    total=sum(len(c.lengths)//32 for c in caches)
    warm=math.ceil(total*.05)
    stats=[]
    with (ROOT/f'{name}_steps.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','step','lr','bce','geometry','loss','grad_norm','scale','seconds'])
        for epoch,cache in enumerate(caches,1):
            net.train()
            for ix in batches(cache.lengths,seed=SEED+epoch):
                assert len(ix)==32
                lr=.0002*min((step+1)/warm,(total-step)/(total-warm))
                optimizer.param_groups[0]['lr']=lr
                batch=cache.batch(ix)
                # Retry only overflowing gradient steps. Do not silently skip examples.
                for attempt in range(6):
                    optimizer.zero_grad(set_to_none=True)
                    logits,h=forward(net,batch,head)
                    ce=F.binary_cross_entropy_with_logits(logits,target[ix])
                    geo=1-gram(h)@gram(vectors[ix])
                    weight=.10 if name in ('features','shuffle') else 0.
                    loss=ce+weight*geo
                    assert torch.isfinite(loss)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
                    if step==0 and attempt==0:
                        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in params.values())
                    before=scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale()>=before:
                        break
                    print('scale retry',name,step,attempt,flush=True)
                else:
                    raise FloatingPointError('Repeated overflow')
                step+=1
                writer.writerow([epoch,step,lr,float(ce.detach()),float(geo.detach()),
                                 float(loss.detach()),float(norm),scaler.get_scale(),time.perf_counter()-start])
                if step%48==0 or step==1:
                    f.flush()
                    print(name,step,round(loss.item(),4),round(norm.item(),3),
                          round(time.perf_counter()-start,1),flush=True)
            predictions=score(net,dev,head)
            accuracy=float(((predictions>0)==yval).mean())
            assert all(torch.isfinite(p).all() for p in params.values())
            changed=sum(float(p.detach().norm()) for k,p in params.items() if k.endswith('.high'))
            assert changed>0
            path=ROOT/f'{name}_{epoch}.safetensors'
            save_file(snapshot(params),str(path))
            np.save(ROOT/f'{name}_{epoch}_dev.npy',predictions)
            stats.append(dict(epoch=epoch,accuracy=accuracy,steps=step,changed=changed,
                  seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  checkpoint=str(path),digest=sha(path)))
            print('Development',name,stats[-1],flush=True)
    assert total==step
    save(ROOT/f'{name}_epochs.json',stats)
    return max(stats,key=lambda a:a['accuracy'])


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model,_=load_model('student')
    head=readout(model)
    net=model.model
    params=attach(net)
    initial=snapshot(params)
    # The adapter keys retain the full-model layer numbers at export.
    net.layers=net.layers[SPLIT:]
    dev=Cached('dev')
    caches=[Cached('train'),Cached('reverse')]
    target=np.array([r['y'] for r in read(ROOT/'dev.json')])
    with np.load(ROOT/'dev_student.npz') as f:
        old=f['states'][:,-1,:].astype('f')@head.cpu().numpy()/2
    probe=score(net,dev,head)
    corr=float(np.corrcoef(probe,old)[0,1])
    print('Prefix parity',corr,'max change',abs(probe-old).max(),flush=True)
    assert corr>.999
    save(ROOT/'parity.json',dict(corr=corr,max_diff=float(abs(probe-old).max()),
         params=sum(p.numel() for p in params.values()),seed=SEED))
    signal=teacher_signal(read(ROOT/'train.json'))
    best={}
    for name in ARMS:
        restore(params,initial)
        best[name]=train_arm(name,net,params,head,caches,dev,target,signal)
    winner=max(ARMS[:3],key=lambda k:best[k]['accuracy'])
    checks=['PLAN.md','adapter.py','train.py','prefix.py','sample.py','teacher.py',
            'projection.npz',ROOT/'manifest.json',ROOT/'targets.npz',ROOT/'train_teacher.npz']
    save(ROOT/'selection.json',dict(winner=winner,models=best,files={str(p):sha(p) for p in checks}))
    print('Selected',winner,'lock',sha(ROOT/'selection.json'),flush=True)


if __name__=='__main__':
    main()
