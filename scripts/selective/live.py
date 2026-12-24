"""Reload an exported PEFT model and verify complete greedy Yes/No replies."""
import time
import argparse
from contextlib import nullcontext
from pathlib import Path
import json
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer
from preload import REVISIONS
from frozen import model,seq_batch,rows,TOKENS
from items import ROOT,save,encode


@torch.inference_mode()
def tokens(net,tok,seqs):
    order=sorted(range(len(seqs)),key=lambda j:len(seqs[j]))
    out=[]
    for i in range(0,len(order),32):
        inputs=seq_batch([seqs[j] for j in order[i:i+32]],tok.pad_token_id)
        h=net.get_base_model().model(**inputs).last_hidden_state[:,-1]
        out.append((h@net.get_base_model().lm_head.weight.T).argmax(-1).cpu().numpy())
    return np.concatenate(out)[np.argsort(order)]


def load():
    name,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    net=PeftModel.from_pretrained(model('student'),str(ROOT/'fits/hybrid-17'),
                                  adapter_name='hybrid',is_trainable=False)
    net.eval()
    return net,tok


def run():
    net,tok=load()
    net.load_adapter(str(ROOT/'fits/labels-17'),adapter_name='labels',is_trainable=False)
    raw=rows('test')
    rng=np.random.default_rng(8921)
    ids=np.r_[rng.choice(512,128,False),rng.choice(512,128,False)+512]
    inputs=[t for i in ids for t in raw[i]['ids']]
    y=np.asarray([raw[i]['y'] for i in ids])
    out=[dict(index=ids.tolist(),gpu=torch.cuda.get_device_name(),eos=tok.eos_token_id)]
    for name in ('student','labels','hybrid','hybrid','labels','student'):
        if name!='student':
            net.set_adapter(name)
        net.eval()
        with net.disable_adapter() if name=='student' else nullcontext():
            tokens(net,tok,inputs[:32])
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=time.perf_counter()
            first=tokens(net,tok,inputs)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()/2**20
            second=tokens(net,tok,[s+[int(t)] for s,t in zip(inputs,first)])
        path=ROOT/'test_student.npz' if name=='student' else ROOT/'outputs'/(name+'-17_test.npz')
        with np.load(path) as z:
            changed=int((first!=z['best'][ids].ravel()).sum())
        hit=first.reshape(-1,2)==np.asarray(TOKENS)[y]
        ends=second.reshape(-1,2)==tok.eos_token_id
        rec=dict(arm=name,first=first.tolist(),second=second.tolist(),seconds=elapsed,peak_mib=peak,
                 first_correct=int(hit.sum()),ended=int(ends.sum()),terminated_correct=int((hit&ends).sum()),
                 both=int(hit.all(1).sum()),both_terminated=int((hit&ends).all(1).sum()),changed=changed)
        print(name,round(elapsed,2),'both',rec['both'],rec['both_terminated'],'changes',changed,flush=True)
        out.append(rec)
    save(ROOT/'analysis'/'live.json',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prompt')
    args=parser.parse_args()
    if args.prompt:
        net,tok=load()
        pred=tokens(net,tok,[encode(tok,args.prompt)])
        print(tok.decode(pred.tolist()))
    else:
        run()
