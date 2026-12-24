"""Student-only paired Yes/No inference using the first fixed draw or a score projection."""
import argparse
import json
import time
import numpy as np
import torch
from transformers import AutoTokenizer
from items import ROOT,encode,prompt,save
from preload import REVISIONS
from frozen import model,seq_batch

DEST=ROOT/'analysis'


def export():
    out={}
    with np.load(DEST/'direct.npz') as d:
        for task in ['sst2','qqp']:
            with np.load(DEST/(task+'_heads.npz')) as z:
                out[task+'_aligned']=z['aligned_32'][0]
                out[task+'_response']=d[task+'_teacher']
    with (DEST/'paired.npz').open('xb') as f:
        np.savez(f,**out)


@torch.inference_mode()
def infer(m,tok,examples):
    q=[encode(tok,text) for ex in examples for text in ex['prompts']]
    seq=sorted(range(len(q)),key=lambda i:len(q[i]))
    hidden=[]
    for offset in range(0,len(q),32):
        batch=seq_batch([q[j] for j in seq[offset:offset+32]],tok.pad_token_id)
        z=m.model(**batch).last_hidden_state[:,-1]
        hidden.append(z.cpu().numpy())
    h=np.concatenate(hidden)[np.argsort(seq)].astype('d')
    x=h[::2]-h[1::2]
    assert np.isfinite(x).all()
    with np.load(DEST/'paired.npz') as z:
        out=[]
        for row,v in zip(examples,x):
            task='sst2' if row['task'] in ('sst2','amazon','yelp','sentiment') else 'qqp'
            out.append({a:float(np.r_[v,1.]@z[task+'_'+a]) for a in ('response','aligned')})
    return out


def verify(m,tok):
    export()
    data=json.loads((ROOT/'replication'/'external.json').read_text())
    rng=np.random.default_rng(815)
    ix=np.concatenate([rng.choice([j for j,r in enumerate(data) if r['task']==t and
                                  r['role']=='scored'],64,replace=False)
                       for t in ('amazon','yelp','qqp','labeled_final')])
    rows=[data[i] for i in ix]
    for row in rows:
        assert row['ids']==[encode(tok,q) for q in row['prompts']]
    questions=[dict(prompts=r['prompts'],task=r['task']) for r in rows]
    infer(m,tok,questions[:16])
    timings=[]
    for _ in range(2):
        torch.cuda.synchronize()
        start=time.perf_counter()
        out=infer(m,tok,questions)
        torch.cuda.synchronize()
        timings.append(time.perf_counter()-start)
    report=dict(seconds=timings,n=len(ix),ix=ix.tolist(),outputs=out,
                period=tok.decode([13]),gpu=torch.cuda.get_device_name())
    with np.load(DEST/'external_outputs.npz') as z:
        for k,col in [('aligned','frozen_aligned'),('response','frozen_teacher_direct')]:
            prev=z[col][0,ix]
            curr=np.array([r[k] for r in out])
            report[k]=dict(changed=int(((prev>0)!=(curr>0)).sum()),
                           max_delta=float(abs(prev-curr).max()))
            print(k,report[k])
    save(DEST/'paired_check.json',report)
    print('seconds',timings,'second token',repr(report['period']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--review')
    p.add_argument('--questions',nargs=2)
    args=p.parse_args()
    name,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    net=model('student')
    if args.check:
        verify(net,tok)
    elif args.review or args.questions:
        t='sst2' if args.review else 'qqp'
        texts=[args.review] if args.review else args.questions
        mode='transfer' if args.review else 'test'
        q=[prompt(texts,t,mode,j) for j in (0,1)]
        if max(len(encode(tok,u)) for u in q)>160:
            p.error('Use a shorter input. The study limit is 160 prompt tokens.')
        scores=infer(net,tok,[dict(prompts=q,task=t)])[0]
        print(q[0])
        for k,v in scores.items():
            print(k,'Yes' if v>0 else 'No')
    else:
        p.error('Use --check, --review TEXT or --questions FIRST SECOND')
