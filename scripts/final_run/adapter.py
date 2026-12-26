"""Low-rank Q/V adapters, fixed Qwen Yes/No readout and batched prefix replay."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fetch import ROOT
from items import sha
from prefix import SPLIT,layout,read


class Update(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.base=linear
        self.low=nn.Parameter(torch.empty(8,linear.in_features,device='cuda',dtype=torch.float32))
        self.high=nn.Parameter(torch.zeros(linear.out_features,8,device='cuda',dtype=torch.float32))
        nn.init.kaiming_uniform_(self.low,a=math.sqrt(5))

    def forward(self,x):
        v=F.dropout(x,p=.05,training=self.training)
        return self.base(x)+2*F.linear(F.linear(v,self.low),self.high).to(x.dtype)


def attach(net):
    assert len(net.layers)==28 and set(net.config.layer_types)=={'full_attention'}
    net.requires_grad_(False)
    for layer in net.layers[SPLIT:]:
        a=layer.self_attn
        a.q_proj=Update(a.q_proj)
        a.v_proj=Update(a.v_proj)
    trainable={k:p for k,p in net.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in trainable.values())==409600
    return trainable


def snapshot(params):
    return {k:v.detach().cpu().contiguous().clone() for k,v in params.items()}


@torch.no_grad()
def restore(params,weights):
    assert params.keys()==weights.keys()
    for k,v in params.items():
        assert v.shape==weights[k].shape and torch.isfinite(weights[k]).all()
        v.copy_(weights[k])


def readout(net):
    return (net.lm_head.weight[9454].float()-net.lm_head.weight[2753].float()).detach()


class Cached:
    def __init__(self,key):
        p=ROOT/f'{key}_student.npz'
        assert sha(p)==read(p.with_suffix('.json'))['output']
        with np.load(p) as f:
            self.lengths=f['lengths']
        offsets=np.cumsum(np.r_[0,self.lengths])
        self.ends=torch.tensor(offsets[1:],device='cuda')
        self.x=torch.as_tensor(np.load(key+'.npy',mmap_mode='c'),device='cuda')
        assert self.x.shape==(offsets[-1],1024)

    def batch(self,ix):
        n,mask,pos=layout(self.lengths[ix])
        idx=self.ends[torch.as_tensor(ix,device='cuda')][:,None]-n+torch.arange(n,device='cuda')
        x=self.x[idx.clamp_min(0)].masked_fill(mask[:,:,None]==0,0)
        return dict(inputs_embeds=x,attention_mask=mask,position_ids=pos,use_cache=False)


def batches(lengths,seed=None,size=32):
    rng=np.random.default_rng(seed)
    ids=np.arange(len(lengths))
    if seed is not None:
        rng.shuffle(ids)
    order=ids[np.argsort(lengths[ids],kind='stable')]
    blocks=[order[i:i+size] for i in range(0,len(order),size)]
    if seed is not None:
        rng.shuffle(blocks)
    return blocks


def forward(net,batch,head):
    with torch.autocast('cuda',dtype=torch.float16):
        h=net(**batch).last_hidden_state[:,-1,:].float()
    return h@head/2,h


@torch.no_grad()
def score(net,cache,head):
    net.eval()
    v=np.empty(len(cache.lengths),dtype='d')
    for ix in batches(cache.lengths):
        v[ix]=forward(net,cache.batch(ix),head)[0].cpu().numpy()
    assert np.isfinite(v).all()
    return v


def gram(h):
    h=F.normalize(h-h.mean(dim=0),dim=1,eps=1e-6)
    k=h@h.T
    eye=torch.eye(len(k),dtype=torch.bool,device=k.device)
    return F.normalize(k.masked_fill(eye,0).flatten(),dim=0)
