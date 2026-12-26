"""Cache frozen student activations in Colab. The training cache is reproducible."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from capture import load_model
from fetch import ROOT
from items import sha,save,encode
from sample import queries

SPLIT=18
TAPS=(14,20,25)


def read(p):
    return json.loads(Path(p).read_text())


def ids(tok,row,reverse=False):
    parts=[row['a'],row['b']]
    if reverse:
        parts.reverse()
    return encode(tok,queries(row['domain'],parts)[0])


def layout(lengths):
    width=8*((int(max(lengths))+7)//8)
    ln=torch.as_tensor(lengths,device='cuda')
    mask=(torch.arange(width,device='cuda')[None,:]>=width-ln[:,None]).long()
    return width,mask,(mask.cumsum(1)-1).clamp_min(0)


@torch.no_grad()
def cache(net,tok,key):
    split='train' if key=='reverse' else key
    source=ROOT/(split+'.json')
    rows=read(source)
    seq=[ids(tok,r,key=='reverse') for r in rows]
    lengths=np.array(list(map(len,seq)))
    assert lengths.max()<=160
    offsets=np.cumsum(np.r_[0,lengths])
    dim=net.config.hidden_size
    data=np.lib.format.open_memmap(key+'.npy',mode='w+',dtype='float16',
                                   shape=(int(offsets[-1]),int(dim)))
    index=np.argsort(lengths,kind='stable')
    taps={}
    def hook(layer):
        def copy(module,args,out):
            taps[layer]=out if layer==SPLIT else out[:,-1,:].contiguous()
        return copy
    hooks=[net.model.layers[k-1].register_forward_hook(hook(k)) for k in (*TAPS,SPLIT)]
    frozen=np.empty((len(seq),4,dim),dtype='float16')
    start=time.perf_counter()
    for i in range(0,len(index),48):
        ix=index[i:i+48]
        n,mask,pos=layout(lengths[ix])
        batch=torch.tensor([[tok.pad_token_id]*(n-len(seq[j]))+seq[j] for j in ix],device='cuda')
        taps.clear()
        out=net.model(input_ids=batch,attention_mask=mask,position_ids=pos,use_cache=False)
        frozen[ix]=torch.stack([taps[k] for k in TAPS]+[out.last_hidden_state[:,-1,:]],dim=1).cpu().numpy()
        states=taps[SPLIT].cpu().numpy()
        for j,idx in enumerate(ix):
            data[offsets[idx]:offsets[idx+1]]=states[j,-lengths[idx]:]
        del out
    for h in hooks:
        h.remove()
    data.flush()
    assert np.isfinite(frozen).all()
    dest=ROOT/(key+'_student.npz')
    np.savez(dest,states=frozen,lengths=lengths)
    metadata=dict(rows=len(rows),input=sha(source),output=sha(dest),seconds=time.perf_counter()-start,
                  tokens=int(offsets[-1]),frozen_blocks=SPLIT)
    save(dest.with_suffix('.json'),metadata)
    print(key,metadata,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    model,tokenizer=load_model('student')
    for part in ('train','reverse','dev','test'):
        if not (ROOT/(part+'_student.json')).exists():
            cache(model,tokenizer,part)
