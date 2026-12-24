"""Train only rank-eight Q/V adapters on the four final Qwen3 blocks."""
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from transformers.masking_utils import create_causal_mask
from peft import LoraConfig, get_peft_model

from items import ROOT, sha, save
from frozen import model, read, rows, DEPTH, CACHE, TOKENS, selected


class Bundle:
    def __init__(self, split):
        self.rows=rows(split)
        self.n=len(self.rows)
        self.y=torch.tensor([r['y'] for r in self.rows],device='cuda')
        pieces=torch.load(CACHE/(split+'.pt'),weights_only=True,map_location='cpu')
        length=max(h.size(1) for _,h,_ in pieces)
        self.x=torch.zeros((self.n*2,length,pieces[0][1].size(2)),dtype=torch.float16,device='cuda')
        self.mask=torch.zeros(self.x.shape[:2],dtype=torch.long,device='cuda')
        self.width=np.zeros(self.n*2,dtype='i')
        self.batches=[]
        for indices,h,mask in pieces:
            self.x[indices,-h.size(1):]=h.cuda()
            self.mask[indices,-h.size(1):]=mask.cuda()
            self.width[indices]=h.size(1)
            self.batches.append(np.asarray(indices))
        assert sorted(np.concatenate(self.batches))==list(range(self.n*2))

    def get(self,ix):
        width=int(self.width[ix].max())
        return self.x[ix,-width:],self.mask[ix,-width:]


def build():
    m=model('student')
    layers=list(range(len(m.model.layers)-DEPTH,len(m.model.layers)))
    conf=LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],
                    layers_to_transform=layers,lora_dropout=0.,bias='none',task_type='CAUSAL_LM')
    net=get_peft_model(m,conf)
    trainable=[p for p in net.parameters() if p.requires_grad]
    assert len(trainable)==DEPTH*4
    assert all(p.dtype==torch.float32 for p in trainable)
    return net,trainable


def tail(net,x,mask):
    base=net.get_base_model().model
    pos=(mask.cumsum(-1)-1).clamp_min(0)
    att=create_causal_mask(config=base.config,inputs_embeds=x,attention_mask=mask,
                           cache=None,position_ids=pos)
    rotary=base.rotary_emb(x,pos)
    for layer in base.layers[-DEPTH:]:
        x=layer(x,attention_mask=att,position_embeddings=rotary,position_ids=pos,
                cache=None,use_cache=False)
    return base.norm(x[:,-1:] )[:,0].contiguous()


@torch.no_grad()
def predict(net,data):
    net.eval()
    a=[]
    head=net.get_base_model().lm_head.weight
    for ix in data.batches:
        h=tail(net,*data.get(ix))
        a.append([z.cpu().numpy() for z in selected(h,head)])
    idx=np.argsort(np.concatenate(data.batches))
    cols={}
    for k,z in zip(['logits','best','score'],zip(*a)):
        v=np.concatenate(z)[idx]
        assert np.isfinite(v).all()
        cols[k]=v.reshape(data.n,2,*v.shape[1:])
    return cols


def frozen_data(part,role):
    key=part+'_'+role
    meta=read(key+'.json')
    assert meta['output']==sha(ROOT/(key+'.npz'))
    assert meta['source']==sha(ROOT/(part+'.json'))
    with np.load(ROOT/(key+'.npz')) as z:
        return {k:z[k] for k in z.files}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_frozen(net,data,part):
    with net.disable_adapter():
        actual=predict(net,data)
    ref=frozen_data(part,'student')
    diff=float(np.abs(actual['logits']-ref['logits']).max())
    flipped=int((actual['best']!=ref['best']).sum())
    print('Cached tail check',part,diff,flipped,flush=True)
    if diff>0.1 or flipped>max(2,data.n//100):
        raise ValueError("Cache does not reproduce frozen model")
    return dict(difference=diff,flipped=flipped)


def reference(data):
    info={}
    for way in ('student','teacher'):
        values=frozen_data('train',way)
        logits=torch.from_numpy(values['logits']).cuda().float()
        yes=logits[:,:,1]-logits[:,:,0]
        gap=(yes[:,0]-yes[:,1])/2
        # Remove the initial preference for each question wording using train only.
        gap=gap.reshape(2,-1)
        gap=((gap-gap.mean(1,keepdim=True))/gap.std(1,keepdim=True).clamp_min(.1)).flatten()
        p=gap.sigmoid()
        feats=torch.from_numpy(values['features']).cuda().float()
        outputs=torch.from_numpy(values['best']).cuda()
        success=(outputs==torch.tensor(TOKENS,device='cuda')[data.y]).all(1)
        info[way]=(torch.stack((p,1-p),1),feats,success)
    gate=info['teacher'][2] & ~info['student'][2]
    assert 0<int(gate.sum())<data.n
    return info,gate


def geometry(h):
    # Both tasks contribute eight pairs in each training batch. Compare the
    # pattern of instruction-induced changes within task, even at unequal widths.
    shift=(h[:,0]-h[:,1]).reshape(2,-1,h.size(-1))
    z=F.normalize(shift-shift.mean(1,keepdim=True),dim=-1)
    return z@z.transpose(1,2)


def relation_loss(current,ref):
    n=current.size(-1)
    return (current-ref).square().sum(-1).reshape(-1)/(n-1)


def batches(seed,n,epochs):
    assert n==512
    rng=np.random.default_rng(seed)
    for ep in range(epochs):
        a,b=rng.permutation(n//2),rng.permutation(n//2)+n//2
        for j in range(0,n//2,8):
            yield np.r_[a[j:j+8],b[j:j+8]]
