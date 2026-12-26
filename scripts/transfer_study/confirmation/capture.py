"""One frozen capture for the independent cohort. Neither model can access its key."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cohort_study import prompts
from items import encode
from package.delta import Delta, pad, tokens, DOMAINS
from preload import REVISIONS

from confirmation.common import (CACHE, DATA, CODE, GROUPS, digest, read, save, check_key, domains)


def load(kind):
    if kind=="student":
        model=Delta("delta20",offline=True)
        return model,model.tokenizer
    repo,rev=REVISIONS["teacher"]
    kwargs=dict(revision=rev,local_files_only=True,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(repo,**kwargs)
    model=AutoModelForCausalLM.from_pretrained(repo,**kwargs,use_safetensors=True,
            attn_implementation="sdpa",dtype=torch.float16,device_map={"":"cuda:0"}).eval()
    assert len(model.model.layers)==28 and model.config.hidden_size==2048
    return model,tok


@torch.inference_mode()
def capture(model,tok,part,kind,batch):
    train=part!="held"
    target=CACHE/f"{part}_{kind}.npz"
    stamp=target.with_suffix(".json")
    source=DATA/(part+".json")
    if stamp.exists():
        doc=read(stamp)
        assert digest(target)==doc["sha256"] and digest(source)==doc["rows_hash"]
        assert digest(__file__)==doc["code"] and doc["batch"]==batch
        return
    rows=read(source)
    assert all(("y" in r)==train for r in rows)
    student=kind in ("student","reverse")
    assert train or kind!="reverse"
    torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    def one(r):
        a,b=(r["b"],r["a"]) if kind=="reverse" else (r["a"],r["b"])
        return tokens(tok,a,b,r["domain"]=="qqp")
    seq=[one(r) for r in rows] if student else [encode(tok,p) for r in rows for p in prompts(r)]
    lengths=np.array(list(map(len,seq)))
    assert lengths.max()<=160
    order=np.argsort(lengths,kind="stable")
    count=len(seq)
    taps=(14,20) if student else (14,20,25,28)
    track=student or train
    width=1024 if student else 2048
    hidden=np.empty((count,len(taps),width),dtype=np.float16) if track else None
    scores=np.empty((count,2),dtype=np.float32) if not student else np.empty(count,dtype=np.float64)
    hooks=[]
    if student:
        holder=model.captured
        base=model.model
        g=domains(rows)
        assert all(GROUPS[i]==DOMAINS[i] for i in range(3))
    else:
        holder={}
        base=model.model
        ids=[tok.encode(v,add_special_tokens=False) for v in ("No","Yes")]
        assert all(len(v)==1 for v in ids)
        head=model.lm_head.weight[[i[0] for i in ids]].float()
        def collect(tap):
            def apply(block,inputs,out):
                holder[tap]=out[:,-1,:].contiguous()
            return apply
        if train:
            hooks=[base.layers[k-1].register_forward_hook(collect(k)) for k in taps[:-1]]
    start=time.monotonic()
    try:
        for i in range(0,count,batch):
            ids=order[i:i+batch]
            holder.clear()
            data=pad([seq[j] for j in ids],tok.pad_token_id)
            h=base(**data).last_hidden_state[:,-1,:].contiguous()
            if track:
                holder[taps[-1]]=h
                state=torch.stack([holder[k] for k in taps],dim=1)
                hidden[ids]=state.cpu().numpy()
            if student:
                grp=torch.as_tensor(g[ids],device="cuda")
                score=(state.flatten(1).double()*model.weights[grp]).sum(1)+model.offset[grp]
            else:
                score=h.float() @ head.T
            scores[ids]=score.cpu().numpy()
            if i%(batch*100)==0:
                print(part,kind,i,count,round(time.monotonic()-begin,2),flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        holder.clear()
    result={}
    if student:
        result.update(states=hidden,delta20=scores,lengths=lengths)
    else:
        result.update(logits=scores.reshape(-1,2,2),lengths=lengths.reshape(-1,2))
        if train:
            result.update(h=hidden.reshape(-1,2,4,width),readout=head.cpu().numpy())
        if (CACHE/f"{part}_student.npz").exists():
            with np.load(CACHE/f"{part}_student.npz") as f:
                assert np.array_equal(result["lengths"][:,0],f["lengths"])
    assert all(np.isfinite(v).all() for v in result.values())
    np.savez(target,**result)
    info=dict(sha256=digest(target),rows_hash=digest(source),rows=len(rows),seconds=time.monotonic()-begin,
              setup_seconds=start-begin,part=part,kind=kind,batch=batch,prompts=count,
              tokens=int(lengths.sum()),layers=taps if track else [],gpu=torch.cuda.get_device_name(),
              peak_mib=torch.cuda.max_memory_allocated()/2**20,code=digest(__file__),
              model=REVISIONS["student" if student else "teacher"])
    save(stamp,info)
    print(target,info["sha256"],round(info["seconds"],1),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=("student","teacher"))
    parser.add_argument("parts",nargs="+",choices=("pool_1","held"))
    opt=parser.parse_args()
    check_key()
    torch.set_num_threads(2)
    model,tok=load(opt.role)
    batch=64 if opt.role=="student" else 48
    for p in opt.parts:
        capture(model,tok,p,opt.role,batch)
        if p!="held" and opt.role=="student":
            capture(model,tok,p,"reverse",batch)


if __name__=="__main__":
    main()
