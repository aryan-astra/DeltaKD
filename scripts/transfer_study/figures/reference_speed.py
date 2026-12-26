"""Independent warm development timings for DeltaKD-20 and the two-view references."""
from pathlib import Path
import csv
import json
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from extra_models import ENTAIL
from items import encode
from large import ROLES, prompts
from package.delta import Delta, pad, tokens, DOMAINS
from registry import DIR, read
from restore_study import fingerprint
from score_study import logits, coefficients, folded
from speed import gpu
from student_space import groups, cache, BUDGETS, REPEATS

SEED = 77191


class Reference:
    def __init__(self, name):
        self.name = name
        repo,rev = ENTAIL if name=="nli" else ROLES[name][0]
        kw = dict(revision=rev,local_files_only=True,trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(repo,**kw)
        self.card = dict(repo=repo,revision=rev)
        if name=="nli":
            self.model = AutoModelForSequenceClassification.from_pretrained(
                repo,**kw,use_safetensors=True,dtype=torch.float32).cuda().eval()
            f = np.load("fit/nli_classifier.npz")
            self.w = torch.tensor(f["w"],device="cuda")
            self.bias = torch.tensor(f["bias"],device="cuda")
        else:
            net = AutoModelForCausalLM.from_pretrained(repo,**kw,use_safetensors=True,
                dtype=torch.float16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
            self.model = net.model
            ids = [self.tokenizer.encode(t,add_special_tokens=False) for t in ("No","Yes")]
            assert all(len(t)==1 for t in ids)
            self.readout = net.lm_head.weight[[t[0] for t in ids]].float().detach()
            reg = np.load("fit/calibration.npz")[name]
            self.w = torch.tensor(reg[:,:2],device="cuda")
            self.bias = torch.tensor(reg[:,2],device="cuda")

    def records(self,rows):
        tok = self.tokenizer
        if self.name=="nli":
            pairs = [(r[x],r[y]) for r in rows for x,y in [("a","b"),("b","a")]]
            return tok(*map(list,zip(*pairs)),padding=False,truncation=False,
                       add_special_tokens=True)["input_ids"]
        return [encode(tok,p) for r in rows for p in prompts(r)]

    def prepare(self,items):
        tok=self.tokenizer
        if self.name=="nli":
            assert max(map(len,items))<=self.model.config.max_position_embeddings
            return tok.pad({"input_ids":items},pad_to_multiple_of=8,return_tensors="pt").to("cuda")
        return pad(items,tok.pad_token_id)

    def forward(self,data,g):
        if self.name=="nli":
            out = self.model(**data).logits.double().reshape(-1,2,3)
            x = out[:,:,[0,2]]-out[:,:,1:2]
            z = torch.column_stack((x.mean(1),abs(x[:,0]-x[:,1])))
            return z @ self.w+self.bias
        hidden=self.model(**data).last_hidden_state[:,-1,:].contiguous()
        z=(hidden.float() @ self.readout.T).double().reshape(-1,2,2)
        return ((z[:,:,1]-z[:,:,0])*self.w[g]).sum(1)+self.bias[g]

    def cached(self):
        if self.name=="nli":
            return np.load("out/dev_nli_decision.npy")
        tag="out/dev_large.npz" if self.name=="large" else "run/dev_teacher.npz"
        x = logits(tag)
        g = groups("dev")
        return (x*self.w.cpu().numpy()[g]).sum(1)+self.bias.cpu().numpy()[g]


def cached_student():
    with np.load("fit/low/aligned.npz") as f:
        w,b = coefficients(f)
        return folded(cache("dev").astype("d").reshape(768,-1),w,b,groups("dev"))[:,BUDGETS.index(64)*len(REPEATS)]


def batches(rows,student,ref,size):
    ids = [tokens(student.tokenizer,r["a"],r["b"],r["domain"]=="qqp") for r in rows]
    by_length = np.argsort(list(map(len,ids)),kind="stable").reshape(24,32)
    other = ref.records(rows)
    assert len(other)==2*len(ids)
    if ref.name=="teacher":
        assert other[::2]==ids
    result=[]
    for group in by_length:
        ix = group[16:17] if size==1 else group
        sources = torch.tensor([DOMAINS.index(rows[i]["domain"]) for i in ix],device="cuda")
        a = [ids[k] for k in ix]
        b = [other[2*k+j] for k in ix for j in range(2)]
        result.append((ix,sources,{"delta20":(pad(a,student.tokenizer.pad_token_id),sum(map(len,a))),
                                  ref.name:(ref.prepare(b),sum(map(len,b)))}))
    return result


@torch.inference_mode()
def run(name):
    torch.set_num_threads(2)
    student,ref=Delta("delta20",offline=True),Reference(name)
    order=("delta20",name)
    models=dict(zip(order,(student,ref)))
    rows=read("run/dev.json")
    assert len(rows)==768
    cached={"delta20":cached_student(),name:ref.cached()}
    assert all(a.shape==(768,) and np.isfinite(a).all() for a in cached.values())
    rng=random.Random(SEED)
    table=[]
    details=dict(revision=ref.card,seed=SEED,cohort=fingerprint("run/dev.json"),
                 script=fingerprint(__file__),versions=[torch.__version__,torch.version.cuda],
                 weights={k:sum(p.numel()*p.element_size() for p in v.model.parameters())
                          for k,v in models.items()},runs={},gpu=[gpu()])
    vectors={}
    for size in (1,32):
        data=batches(rows,student,ref,size)
        views={k:np.empty((6,24,size)) for k in models}
        for j in [0,11,22,23,16,1,0,7]:
            ix,g,d=data[j]
            for k,m in models.items():
                t=m.forward(d[k][0],g)
                assert t.shape==(size,) and torch.isfinite(t).all()
        torch.cuda.synchronize()
        for trial in range(6):
            for j in rng.sample(range(24),24):
                ix,g,d=data[j]
                for pos,k in enumerate(rng.sample(order,2)):
                    rhs,ntokens=d[k]
                    torch.cuda.synchronize()
                    active=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    t0=time.perf_counter_ns()
                    result=models[k].forward(rhs,g)
                    torch.cuda.synchronize()
                    ms=(time.perf_counter_ns()-t0)*1e-6
                    peak=(torch.cuda.max_memory_allocated()-active)/2**20
                    views[k][trial,j]=result.cpu().numpy()
                    table.append(dict(pair=name,batch=size,round=trial,stratum=j,head=k,position=pos,
                         prompts=len(rhs["input_ids"]),padded=int(rhs["input_ids"].shape[1]),
                         tokens=ntokens,ms=ms,extra_mib=peak))
                    del result
            details["gpu"].append(gpu())
        sample=np.stack([d[0] for d in data])
        vectors[str(size)+"_index"]=sample
        for k,a in views.items():
            assert np.isfinite(a).all()
            exact=cached[k][sample]
            diff=float(abs(a-exact).max())
            share=float(((a>0)!=(exact>0)).mean())
            scale=float(np.corrcoef(a[0].ravel(),exact.ravel())[0,1])
            info=dict(max_change=diff,disagree=share,correlation=scale,
                      repeat_max=float(abs(a-a[0]).max()),ms=float(np.mean([
                          r["ms"] for r in table if r["head"]==k and r["batch"]==size])))
            print(name,size,k,info,flush=True)
            assert share<.1 and scale>.97
            tag=k+"_"+str(size)
            details["runs"][tag]=info
            vectors[tag]=a
            vectors[tag+"_cached"]=exact
    assert len(table)==576
    file=DIR/("speed_"+name)
    with file.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    np.savez(file.with_suffix(".npz"),**vectors)
    details["hash"]={ext:fingerprint(file.with_suffix(ext)) for ext in (".csv",".npz")}
    file.with_suffix(".json").write_text(json.dumps(details,indent=2))


if __name__=="__main__":
    run(sys.argv[1])
