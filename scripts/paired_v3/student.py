"""Run the compact Qwen3 student. Only class labels for known pair tasks are supported."""
import argparse

import numpy as np
import torch

from capture import load_model, LAYERS
from items import encode, prompt

SOURCES = ('qqp', 'paws', 'redis')


def questions(group, a, b):
    if group not in SOURCES:
        raise ValueError('Unknown calibration source')
    texts = [' '.join(t.split()) for t in (a,b)]
    if any(not v or '<|' in v or '|>' in v for v in texts):
        raise ValueError('Supply two nonempty sentences without control tokens')
    split = 'test' if group == 'qqp' else 'transfer'
    return [prompt(texts, group, split, k) for k in (0, 1)]


@torch.inference_mode()
def predict(model, tok, heads, rows, mode):
    if mode not in ('one', 'two') or not rows:
        raise ValueError('Supply examples and a valid prompt budget')
    width = 1 if mode == 'one' else 2
    ids = [encode(tok,q) for r in rows for q in r['prompts'][:width]]
    if max(map(len,ids)) > 160:
        raise ValueError('Input exceeds the 160-token prompt limit')
    order = sorted(range(len(ids)), key=lambda i:len(ids[i]))
    out = []
    for start in range(0,len(order),48):
        batch = [ids[i] for i in order[start:start+48]]
        size = 8*((max(map(len,batch))+7)//8)
        x = torch.tensor([[tok.pad_token_id]*(size-len(v))+v for v in batch], device='cuda')
        mask = torch.tensor([[0]*(size-len(v))+[1]*len(v) for v in batch], device='cuda')
        result = model.model(input_ids=x, attention_mask=mask,
                     position_ids=(mask.cumsum(1)-1).clamp_min(0),
                     use_cache=False, output_hidden_states=True)
        h = torch.cat([result.hidden_states[k][:,-1,:] for k in LAYERS],dim=1)
        out.append(h.cpu().numpy())
        del result
    states = np.concatenate(out)[np.argsort(order)].astype('d')
    states = states.reshape(len(rows),width,-1).mean(1)
    sources = np.array([r['task'] for r in rows])
    values = np.full(len(rows),np.nan)
    for group in np.unique(sources):
        w = heads[mode+'_'+group]
        ix = sources == group
        values[ix] = states[ix] @ w[:-1]+w[-1]
    assert np.isfinite(values).all()
    return values, sum(map(len,ids))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', choices=SOURCES, required=True)
    p.add_argument('--mode', choices=['one','two'], default='one')
    p.add_argument('a')
    p.add_argument('b')
    args = p.parse_args()
    row = dict(task=args.source, prompts=questions(args.source,args.a,args.b))
    model,tok = load_model('student')
    with np.load('projection.npz') as heads:
        values,_ = predict(model,tok,heads,[row],args.mode)
    print('same meaning' if values[0] > 0 else 'different meaning')


if __name__ == '__main__':
    main()
