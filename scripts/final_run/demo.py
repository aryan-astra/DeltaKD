"""Student-only inference using the exported adapters and the pinned Qwen backbone."""
import argparse
import numpy as np
import torch
from safetensors.torch import load_file

from adapter import attach,restore,forward,readout
from capture import load_model
from prefix import ids,layout


def load():
    net,tok=load_model('student')
    restore(attach(net.model),load_file('student.safetensors'))
    net.eval()
    return net,tok


@torch.no_grad()
def classify(net,tok,rows):
    seq=[ids(tok,r) for r in rows]
    if not seq or max(map(len,seq))>160:
        raise ValueError('Expected at least one example and at most 160 tokens per prompt')
    order=np.argsort([len(s) for s in seq],kind='stable')
    head=readout(net)
    values=np.empty(len(rows))
    for i in range(0,len(rows),48):
        ix=order[i:i+48]
        n,m,p=layout([len(seq[j]) for j in ix])
        x=torch.tensor([[tok.pad_token_id]*(n-len(seq[j]))+seq[j] for j in ix],device='cuda')
        batch=dict(input_ids=x,position_ids=p,attention_mask=m,use_cache=False)
        values[ix]=forward(net.model,batch,head)[0].cpu().numpy()
    assert np.isfinite(values).all()
    return values


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--questions',action='store_true')
    arg.add_argument('first')
    arg.add_argument('second')
    opts=arg.parse_args()
    a,b=[' '.join(v.split()) for v in (opts.first,opts.second)]
    if any(not v or '<|' in v or '|>' in v for v in (a,b)):
        arg.error('Specify two nonempty texts without control tokens')
    row=dict(domain='qqp' if opts.questions else 'paws',a=a,b=b)
    value=classify(*load(),[row])[0]
    print('same meaning' if value>0 else 'different meaning')
