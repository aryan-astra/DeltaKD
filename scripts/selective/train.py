"""Matched optimization. Never load held-out prompts or scores in this process."""
import json
import time
import sys
import numpy as np
import torch
from peft import get_peft_model_state_dict
from safetensors.torch import save_file
from core import (Bundle,build,batches,seed_all,tail,check_frozen,predict,TOKENS)
from items import ROOT,save,sha
from objective import Objective

ARMS=('labels','self','outputs','dense','gate_only','shuffled','hybrid','self_only')
SEEDS=(17,42,73)
EPOCHS=2
LR=.0003


def initialize(net,seed):
    seed_all(seed)
    for mod in net.modules():
        if hasattr(mod,'lora_A') and hasattr(mod,'reset_lora_parameters'):
            mod.reset_lora_parameters('default',init_lora_weights=True)
    net.zero_grad(set_to_none=True)


def train(net,params,trainset,dev,obj,arm,seed,dest):
    path=dest/f'{arm}-{seed}'
    initialize(net,seed)
    net.train()
    head=net.get_base_model().lm_head.weight[TOKENS].float()
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=.01)
    scale=torch.amp.GradScaler('cuda',init_scale=128)
    ids=list(batches(seed,trainset.n,EPOCHS))
    history=[]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for step,ix in enumerate(ids):
        frac=step/len(ids)
        rate=LR*min((step+1)/4.,1.)*(.15+.85*(1+np.cos(np.pi*frac))/2)
        opt.param_groups[0]['lr']=rate
        opt.zero_grad(set_to_none=True)
        sel=torch.as_tensor(ix,device='cuda')
        flat=(ix[:,None]*2+np.arange(2)[None,:]).ravel()
        h=tail(net,*trainset.get(flat)).reshape(len(ix),2,-1).float()
        loss,vec=obj(arm,sel,h,h@head.T)
        scale.scale(loss).backward()
        scale.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        before=scale.get_scale()
        scale.step(opt)
        scale.update()
        if scale.get_scale()<before:
            raise ValueError('Skipped update')
        history.append([step,rate,norm.item(),*vec.tolist(),time.perf_counter()-start])
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    path.mkdir()
    state={k:v.detach().contiguous().cpu() for k,v in get_peft_model_state_dict(
           net,save_embedding_layers=False).items()}
    assert all(torch.isfinite(z).all() for z in state.values())
    save_file(state,str(path/'adapter_model.safetensors'))
    net.peft_config['default'].save_pretrained(str(path))
    out=predict(net,dev)
    correct=out['best']==np.asarray(TOKENS)[dev.y.cpu().numpy()]
    np.savez(path/'dev.npz',**out)
    np.savez(path/'fit.npz',history=np.asarray(history),order=np.asarray(ids))
    record=dict(arm=arm,seed=seed,steps=len(ids),epochs=EPOCHS,seconds=elapsed,peak_mib=peak,
                dev_acc=float(correct.mean()),dev_both=float(correct.all(1).mean()),
                weights=sha(path/'adapter_model.safetensors'),
                stats=['step','lr','norm','loss','hard','soft','relation','seconds'])
    save(path/'fit.json',record)
    print(arm,seed,round(elapsed,2),round(record['dev_acc'],4),round(record['dev_both'],4),flush=True)


def main(pilot):
    dest=ROOT/('pilot' if pilot else 'fits')
    dest.mkdir(exist_ok=True)
    seed_all(17)
    net,params=build()
    trainset=Bundle('train')
    dev=Bundle('dev')
    check_frozen(net,dev,'dev')
    obj=Objective(trainset)
    print('parameters',sum(p.numel() for p in params),'selected',obj.gate.sum().item(),flush=True)
    if not (dest/'targets.npz').exists():
        np.savez(dest/'targets.npz',gate=obj.gate.cpu().numpy(),self_p=obj.self_p.cpu().numpy(),
                 teacher_p=obj.teacher_p.cpu().numpy(),permutation=obj.fakes.cpu().numpy(),
                 gold=trainset.y.cpu().numpy(),student_correct=obj.pass_s.cpu().numpy(),
                 teacher_correct=obj.pass_t.cpu().numpy())
    for seed in SEEDS[:1] if pilot else SEEDS:
        for arm in (['labels','hybrid'] if pilot else np.random.default_rng(seed).permutation(ARMS).tolist()):
            if (dest/f'{arm}-{seed}'/'fit.json').exists():
                continue
            train(net,params,trainset,dev,obj,arm,seed,dest)


if __name__=='__main__':
    main('--pilot' in sys.argv)
