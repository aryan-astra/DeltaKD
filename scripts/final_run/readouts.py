"""Fold the stored baseline normalizers into their linear heads. No fitting."""
import argparse
import numpy as np
import torch

from capture import load_model
from fetch import ROOT
from prefix import ids,layout,read
from sample import MAIN
from items import save,sha


def export():
    with np.load(ROOT/'train_student.npz') as f:
        x=f['states'].astype('d')
    domain=np.array([r['domain'] for r in read(ROOT/'train.json')])
    w=np.load(ROOT/'frozen_heads.npy')
    bundle={}
    for group in (*MAIN,'parade'):
        v=x[domain==group] if group in MAIN else x
        mu=v.mean(0)
        scale=np.sqrt(np.square(v-mu).sum(-1).mean(0))*2
        linear=w/np.repeat(scale,mu.shape[-1])[:,None]
        bundle[group]=np.vstack([linear,-mu.ravel()@linear])
    with open('readouts.npz','xb') as f:
        np.savez(f,**bundle)
    with np.load('readouts.npz') as heads:
        with np.load(ROOT/'test_student.npz') as f:
            test=f['states'].astype('d')
        groups=np.array([r['domain'] for r in read(ROOT/'test.json')])
        result=np.full((len(test),2),np.nan)
        for g in heads:
            m=groups==g
            result[m]=test[m].reshape(m.sum(),-1)@heads[g][:-1]+heads[g][-1]
    with np.load(ROOT/'predictions.npz') as f:
        reference=np.column_stack([f['frozen_labels'],f['frozen_scores']])
    error=float(np.abs(result-reference).max())
    assert error<1e-8 and np.array_equal(result>0,reference>0)
    save(ROOT/'readouts.json',dict(max_error=error,digest=sha('readouts.npz')))
    print('Verified both frozen heads',error)


@torch.no_grad()
def infer(group,parts):
    model,tok=load_model('student')
    seq=ids(tok,dict(domain=group,a=parts[0],b=parts[1]))
    if len(seq)>160:
        raise ValueError('Prompt exceeds 160 tokens')
    n,mask,pos=layout([len(seq)])
    x=torch.tensor([[tok.pad_token_id]*(n-len(seq))+seq],device='cuda')
    out=model.model(input_ids=x,attention_mask=mask,position_ids=pos,
                    output_hidden_states=True,use_cache=False)
    hidden=torch.cat([out.hidden_states[k][0,-1] for k in (14,20,25,28)])
    with np.load('readouts.npz') as f:
        v=np.r_[hidden.double().cpu().numpy(),1.]@f[group]
    for k,s in zip(['frozen_labels','frozen_scores'],v):
        print(k,'same meaning' if s>0 else 'different meaning')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument('--export',action='store_true')
    opt.add_argument('--source',choices=[*MAIN,'parade'])
    parser.add_argument('text',nargs='*')
    args=parser.parse_args()
    if args.export:
        export()
    else:
        parts=[' '.join(v.split()) for v in args.text]
        if len(parts)!=2 or any(not s or '<|' in s or '|>' in s for s in parts):
            parser.error('Supply two nonempty texts without control tokens')
        infer(args.source,parts)
