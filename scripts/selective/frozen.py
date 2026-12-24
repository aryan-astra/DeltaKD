"""Collect frozen training references and exact prefix activations on the GPU."""
import time
import json
import sys
from pathlib import Path
import gc
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from preload import REVISIONS
from items import ROOT,save,sha,encode

CACHE=Path("prefix")
DEPTH=4
TOKENS=[2753,9454]  # No, Yes


def read(name):
    return json.loads((ROOT/name).read_text())


def rows(split):
    key=split+'.json'
    if read('inputs.json')[key]!=sha(ROOT/key):
        raise ValueError("Data changed")
    return read(key)


def model(role):
    name,rev=REVISIONS[role]
    m=AutoModelForCausalLM.from_pretrained(name,revision=rev,local_files_only=True,
                    dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    assert not m.model.has_sliding_layers
    m.requires_grad_(False)
    return m


def seq_batch(seqs,pad_id):
    width=((max(map(len,seqs))+7)//8)*8
    ids=torch.tensor([[pad_id]*(width-len(t))+t for t in seqs],device='cuda')
    mask=torch.tensor([[0]*(width-len(t))+[1]*len(t) for t in seqs],device='cuda')
    return dict(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),
                use_cache=False)


def selected(h,head):
    full=h@head.T
    return full[:,TOKENS].float(),full.argmax(-1),full.max(-1).values.float()


@torch.no_grad()
def collect(m,tok,role,split):
    data=rows(split)
    key=split+'_'+role
    if (ROOT/(key+'.npz')).exists():
        raise FileExistsError(key)
    prompts=[seq for row in data for seq in row['ids']]
    assert all(encode(tok,s)==a for row in data for s,a in zip(row['prompts'],row['ids']))
    assert [tok.encode(k,add_special_tokens=False)[0] for k in ('No','Yes')]==TOKENS
    order=sorted(range(len(prompts)),key=lambda j:len(prompts[j]))
    inverse=np.argsort(order)
    cap=[]
    record=[]
    traces=[]
    if role=='student':
        hook=m.model.layers[-DEPTH].register_forward_pre_hook(lambda module,inputs:cap.append(inputs[0]))
    padded=0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for j in range(0,len(order),32):
        ids=order[j:j+32]
        block=[prompts[i] for i in ids]
        batch=seq_batch(block,tok.pad_token_id)
        cap.clear()
        h=m.model(**batch).last_hidden_state[:,-1].contiguous()
        logits,best,score=selected(h,m.lm_head.weight)
        padded+=batch['input_ids'].numel()
        if role=='student':
            assert len(cap)==1
            traces.append((ids,cap[0].cpu(),batch['attention_mask'].cpu()))
        record.append([t.cpu().numpy() for t in (h,logits,best,score)])
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    if role=='student':
        hook.remove()
        CACHE.mkdir(exist_ok=True)
        torch.save(traces,CACHE/(split+'.pt'))
    vals=[np.concatenate(a)[inverse] for a in zip(*record)]
    assert all(np.isfinite(a).all() for a in vals)
    cols=['features','logits','best','score']
    dest=ROOT/(key+'.npz')
    np.savez(dest,**{k:z.reshape(len(data),2,*z.shape[1:]) for k,z in zip(cols,vals)})
    info=dict(n=len(data),seconds=elapsed,tokens=sum(map(len,prompts)),padded=padded,
              source=sha(ROOT/(split+'.json')),model=REVISIONS[role],
              peak_mib=torch.cuda.max_memory_allocated()/2**20,output=sha(dest))
    save(ROOT/(key+'.json'),info)
    print(key,len(data),round(elapsed,2),flush=True)
    if split in ('train','dev'):
        hit=vals[2].reshape(-1,2)==np.array(TOKENS)[np.array([r['y'] for r in data])]
        print('Exact first token; both instructions:',hit.mean(),hit.all(1).mean(),flush=True)


def main(parts):
    for role in ('student','teacher'):
        name,rev=REVISIONS[role]
        tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
        m=model(role)
        for split in parts:
            collect(m,tok,role,split)
        del m
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    main(sys.argv[1:] or ['train','dev'])
