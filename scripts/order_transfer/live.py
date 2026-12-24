"""Measure actual adaptive execution against vanilla four-pass scoring on a T4."""
import copy
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from capture import encode, LETTERS, REVISIONS
from data import ROOT, digest, save


class Runner:
    def __init__(self):
        name, rev=REVISIONS['student']
        self.tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(
            name,revision=rev,local_files_only=True,dtype=torch.float16,
            attn_implementation='sdpa').cuda().eval()
        self.letter=self.model.lm_head.weight[
            [self.tok.encode(k,add_special_tokens=False)[0] for k in LETTERS]].float()
        original=ALL_ATTENTION_FUNCTIONS['sdpa']
        self.buffers=[]
        def probe(module,query,key,value,mask,**kwargs):
            n,h,_,d=query.shape
            tokens=key.transpose(1,2)[self.idx,self.offsets].transpose(1,2)
            q=query[:,:,-1].reshape(n,key.size(1),-1,d)
            pair=(q@tokens.transpose(-1,-2))*module.scaling
            self.buffers.append(pair.reshape(n,h,4,3).permute(0,2,3,1))
            return original(module,query,key,value,mask,**kwargs)

        AttentionInterface.register("audit_probe",probe)
        for layer in self.model.model.layers:
            layer.self_attn.config=copy.copy(layer.self_attn.config)
        self.policy=json.loads((ROOT/'stopping.json').read_text())['configs']
        with np.load(ROOT/'model.npz') as m:
            self.sd=m['sd']
            self.bias=m['b']
            self.w=m['w'][:,list(m['names']).index('aligned')]

    def batch(self, rows, ix, rotation, method):
        if not len(ix):
            return np.empty((0,4)), np.empty((0,4))
        enabled=method=='aligned'
        for layer in self.model.model.layers:
            layer.self_attn.config._attn_implementation='audit_probe' if enabled else 'sdpa'
        pairs=[encode(self.tok,rows[i],rotation) for i in ix]
        order=sorted(range(len(ix)),key=lambda i:len(pairs[i][0]))
        start=0
        letters=np.empty((len(ix),4),dtype='f')
        correction=np.empty_like(letters)
        while start<len(ix):
            block=order[start:start+64]
            while len(block)>1 and len(block)*len(pairs[block[-1]][0])>7168:
                block.pop()
            start+=len(block)
            width=(len(pairs[block[-1]][0])+7)//8*8
            ids=np.full((len(block),width),self.tok.pad_token_id,dtype=np.int64)
            att=np.zeros_like(ids)
            anchors=np.empty((len(block),4,3),dtype=np.int64)
            for j,k in enumerate(block):
                toks,a=pairs[k]
                ids[j,-len(toks):]=toks
                att[j,-len(toks):]=1
                if enabled:
                    anchors[j]=np.array(a)+width-len(toks)
            if enabled:
                self.idx=torch.arange(len(block),device='cuda')[:,None]
                self.offsets=torch.from_numpy(anchors.reshape(len(block),12)).cuda()
            self.buffers.clear()
            att=torch.from_numpy(att).cuda()
            out=self.model.model(input_ids=torch.from_numpy(ids).cuda(),attention_mask=att,
                position_ids=(att.cumsum(-1)-1).clamp_min(0),use_cache=False)
            l=(out.last_hidden_state[:,-1].float()@self.letter.T).cpu().numpy()
            l=l-l.mean(1,keepdims=True)
            letters[block]=l
            if enabled:
                q=torch.cat(self.buffers,-1).reshape(len(block),4,-1).float().cpu().numpy()
                q=q-q.mean(1,keepdims=True)
                joint=np.concatenate([q,l[:,:,None]],-1)
                correction[block]=((joint-self.bias)/self.sd)@self.w
            else:
                correction[block]=l-self.bias[:,-1]
            del out
        return np.roll(letters,rotation,axis=1),np.roll(correction,rotation,axis=1)

    def run(self,rows,method):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        ix=np.arange(len(rows))
        raw=np.zeros((len(rows),4))
        acc=np.zeros_like(raw)
        choice=np.full(len(rows),-1)
        calls=np.zeros(len(rows),int)
        for r in (0,2,1,3):
            kind=method if r in (0,2) else 'four'
            logits,scores=self.batch(rows,ix,r,kind)
            calls[ix]+=1
            raw[ix]+=logits
            if method!='four' and r in (0,2):
                acc[ix]+=scores
                top=np.sort(acc[ix],axis=1)
                threshold=self.policy[method+'_2']['t1' if r==0 else 't2']
                done=(top[:,-1]-top[:,-2])>=threshold*(1 if r==0 else 2)
                choice[ix[done]]=acc[ix[done]].argmax(1)
                ix=ix[~done]
        choice[ix]=raw[ix].argmax(1)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        return dict(method=method,seconds=elapsed,calls=calls.tolist(),choice=choice.tolist(),
                    peak_mib=torch.cuda.max_memory_allocated()/2**20)

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    assert digest(ROOT/'model.npz')==json.loads((ROOT/'lock.json').read_text())['files']['model.npz']
    runner=Runner()
    data=json.loads((ROOT/'test.json').read_text())
    index=np.random.default_rng(9061).choice(len(data),512,replace=False)
    inputs=[dict(question=data[i]['question'],options=data[i]['options']) for i in index]
    for method in ['four','aligned','centered']:
        runner.run(inputs[:64],method)
    runs=[]
    for method in ['four','aligned','centered','centered','aligned','four']:
        r=runner.run(inputs,method)
        runs.append(r)
        print(method,round(r['seconds'],3),sum(r['calls']),flush=True)
    ref=np.array(runs[0]['choice'])
    y=np.array([data[i]['label'] for i in index])
    with np.load(ROOT/'scores.npz') as z, np.load(ROOT/'routes.npz') as routes:
        for r in runs:
            p=np.array(r['choice'])
            assert np.all((p>=0)&(p<4))
            cached=z['raw'][index].mean(1).argmax(1) if r['method']=='four' else routes[r['method']+'_2'][0,index,0]
            r.update(correct=int((p==y).sum()),changed=int((p!=ref).sum()),
                     replay_delta=int((p!=cached).sum()))
            print(r['method'],r['correct'],r['changed'],r['replay_delta'])
    save(ROOT/'live.json',dict(seed=9061,index=index.tolist(),runs=runs,
                                 gpu=torch.cuda.get_device_name()))


if __name__=='__main__':
    main()
