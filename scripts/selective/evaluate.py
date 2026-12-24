"""Restore every adapter, reproduce dev outputs and collect held-out predictions."""
import json
import time
import numpy as np
import torch
from peft import set_peft_model_state_dict, get_peft_model_state_dict
from safetensors.torch import load_file
from core import Bundle,check_frozen,predict,build,seed_all
from items import ROOT,sha,save
from frozen import read
from train import ARMS,SEEDS
from freeze import locked


def restore(net,sub):
    path=sub/'adapter_model.safetensors'
    fit=json.loads((sub/'fit.json').read_text())
    assert fit['weights']==sha(path)
    state=load_file(str(path))
    r=set_peft_model_state_dict(net,state)
    assert not r.unexpected_keys
    copy=get_peft_model_state_dict(net,save_embedding_layers=False)
    assert set(state)==set(copy)
    assert all(torch.equal(state[k],copy[k].cpu()) for k in state)


def run():
    assert read('lock.json')['files']==locked()
    dest=ROOT/'outputs'
    dest.mkdir(exist_ok=True)
    net,trainable=build()
    groups={k:Bundle(k) for k in ['dev','test','transfer']}
    checks={k:check_frozen(net,v,k) for k,v in groups.items()}
    order=[(k,s) for s in SEEDS for k in ARMS]
    for arm,seed in order:
        key=arm+'-'+str(seed)
        base=ROOT/'fits'/key
        if (dest/(key+'.json')).exists():
            continue
        restore(net,base)
        dev=predict(net,groups['dev'])
        with np.load(base/'dev.npz') as z:
            assert np.array_equal(dev['best'],z['best'])
            np.testing.assert_allclose(dev['logits'],z['logits'],atol=1e-4)
        log={}
        for k in ('test','transfer'):
            torch.cuda.synchronize()
            start=time.perf_counter()
            output=predict(net,groups[k])
            torch.cuda.synchronize()
            path=dest/(key+'_'+k+'.npz')
            elapsed=time.perf_counter()-start
            np.savez(path,**output)
            log[k]=dict(seconds=elapsed,sha=sha(path))
        log['weights']=sha(base/'adapter_model.safetensors')
        save(dest/(key+'.json'),log)
        print(key,'restored and scored',round(log['test']['seconds']+log['transfer']['seconds'],2),flush=True)
    save(dest/'checks.json',dict(base_cache=checks,lock=sha(ROOT/'lock.json'),adapters=len(order)))


if __name__=='__main__':
    seed_all(17)
    run()
