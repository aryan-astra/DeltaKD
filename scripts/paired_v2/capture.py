"""Frozen multi-layer pass. No answer labels are read by the model."""
import sys
from pathlib import Path
import time
import json
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from items import ROOT,save,sha,encode
from preload import REVISIONS

LAYERS=[14,20,25,28]


def load_model(role):
    name,rev=REVISIONS[role]
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(name,revision=rev,local_files_only=True,
          dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    assert len(m.model.layers)==28
    return m,tok


@torch.inference_mode()
def extract(m,tok,prompts):
    seq=[encode(tok,text) for text in prompts]
    assert max(map(len,seq))<=160
    order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
    activations={}
    def hook(k):
        def collect(module,inputs,output):
            activations[k]=output[:,-1,:].contiguous()
        return collect
    hooks=[m.model.layers[k-1].register_forward_hook(hook(k)) for k in LAYERS[:-1]]
    taps=[]
    margins=[]
    ids=[tok.encode(c,add_special_tokens=False) for c in ['No','Yes']]
    assert ids==[[2753],[9454]]
    readout=m.lm_head.weight[[2753,9454]].float()
    try:
        for start in range(0,len(order),48):
            batch=[seq[i] for i in order[start:start+48]]
            length=((max(map(len,batch))+7)//8)*8
            tokens=torch.tensor([[tok.pad_token_id]*(length-len(t))+t for t in batch],device='cuda')
            mask=torch.tensor([[0]*(length-len(t))+[1]*len(t) for t in batch],device='cuda')
            activations.clear()
            out=m.model(input_ids=tokens,attention_mask=mask,use_cache=False,
                        position_ids=(mask.cumsum(1)-1).clamp_min(0))
            activations[28]=out.last_hidden_state[:,-1].contiguous()
            logits=activations[28].float()@readout.T
            taps.append(torch.stack([activations[k] for k in LAYERS],dim=1).cpu().numpy())
            margins.append(logits.cpu().numpy())
            del out
    finally:
        for h in hooks:
            h.remove()
    inv=np.argsort(order)
    hs=np.concatenate(taps)[inv]
    raw=np.concatenate(margins)[inv]
    assert np.isfinite(hs).all() and np.isfinite(raw).all()
    return hs.reshape(-1,2,*hs.shape[1:]),raw.reshape(-1,2,2)


def main(role,splits):
    torch.set_num_threads(2)
    m,tok=load_model(role)
    for split in splits:
        src=ROOT/(split+'.json')
        rows=json.loads(src.read_text())
        dest=ROOT/(split+'_'+role+'.npz')
        if dest.exists():
            assert json.loads(dest.with_suffix('.json').read_text())['output']==sha(dest)
            continue
        questions=[s for r in rows for s in r['prompts']]
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        x,l=extract(m,tok,questions)
        elapsed=time.perf_counter()-start
        np.savez(dest,h=x,logits=l)
        meta=dict(n=len(rows),seconds=elapsed,layers=LAYERS,model=REVISIONS[role],
                  gpu=torch.cuda.get_device_name(),output=sha(dest),input=sha(src),
                  memory_mib=torch.cuda.max_memory_allocated()/2**20)
        save(dest.with_suffix('.json'),meta)
        print(role,split,meta,flush=True)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
