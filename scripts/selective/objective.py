"""Filtered relational alignment of the hidden change between opposite instructions."""
import numpy as np
import torch
from torch.nn import functional as F
from core import reference


class Anchors:
    """Cosines to frozen train-only examples. Student and teacher need no common width."""
    def __init__(self,h,domain,mask):
        d=h[:,0]-h[:,1]
        self.ids=mask.nonzero().flatten()
        self.group=domain[self.ids]
        self.mu=torch.stack([d[(domain==g)&mask].mean(0) for g in range(2)])
        self.bank=F.normalize(d[self.ids]-self.mu[self.group],dim=-1)
        self.domain=domain

    def score(self,h,ix):
        centered=h[:,0]-h[:,1]-self.mu[self.domain[ix]]
        return F.normalize(centered,dim=-1)@self.bank.T


class Objective:
    def __init__(self,data):
        info,self.gate=reference(data)
        self.self_p,self.hs,self.pass_s=info['student']
        self.teacher_p,self.ht,self.pass_t=info['teacher']
        self.y=data.y.float()
        self.group=torch.arange(data.n,device='cuda')//(data.n//2)
        assert [r['task'] for r in data.rows]==['sst2']*256+['qqp']*256
        full=torch.ones_like(self.gate)
        self.pairs={}
        for key,mask in (('full',full),('filtered',self.gate)):
            a=Anchors(self.hs,self.group,mask)
            b=Anchors(self.ht,self.group,mask)
            ids=a.ids
            assert torch.equal(b.ids,ids)
            self.pairs[key]=(a,b,b.score(self.ht[ids],ids),ids)
        self.same=self.pairs['full'][0]
        index=torch.arange(data.n,device='cuda')
        self.ss=self.same.score(self.hs,index)
        self.fakes=torch.arange(data.n,device='cuda')
        for g in range(2):
            for y in (0,1):
                ix=(self.gate&(self.group==g)&(data.y[:,0]==y)).nonzero().flatten()
                if len(ix)>1:
                    self.fakes[ix]=ix.roll(1)
        self.perm=self.fakes[self.gate]
        self.fake_map=torch.searchsorted(self.pairs['filtered'][3],self.perm)

    def align(self,ix,h,kind):
        # Compare to other anchors within task. Remove the sample's own column.
        a,b,grid,ids=self.pairs[kind]
        choose=torch.searchsorted(ids,ix)
        if kind=='filtered':
            choose=choose.clamp_max(len(ids)-1)
        target=grid[choose]
        sim=a.score(h,ix)
        mask=(ix[:,None]!=ids)&(self.group[ix,None]==a.group)
        return sim,target,mask,choose

    def __call__(self,arm,ix,h,logits):
        ref=self.y[ix]
        margin=logits[:,:,1]-logits[:,:,0]
        hard=F.binary_cross_entropy_with_logits(margin,ref)
        chosen=self.gate[ix]
        if arm=='dense' or arm=='outputs':
            p=self.teacher_p[ix]
        elif arm in ('hybrid','shuffled','gate_only'):
            p=torch.where(chosen[:,None],self.teacher_p[ix],self.self_p[ix])
        else:
            p=self.self_p[ix]
        soft=F.binary_cross_entropy_with_logits(margin,p)
        base=self.same.score(h,ix)
        mask=(ix[:,None]!=self.same.ids)&(self.group[ix,None]==self.same.group)
        self_loss=((base-self.ss[ix]).square()*mask).sum(1)/mask.sum(1)
        if arm in ('dense','hybrid','shuffled'):
            kind='full' if arm=='dense' else 'filtered'
            z,t,m,loc=self.align(ix,h,kind)
            if arm=='shuffled':
                # Permute both axes within task and class to break exact correspondence.
                t=self.pairs['filtered'][2][self.fake_map[loc]][:,self.fake_map]
            dist=((z-t).square()*m).sum(1)/m.sum(1)
            geo=dist.mean() if arm=='dense' else torch.where(chosen,dist,self_loss).mean()
        else:
            geo=self_loss.mean()
        if arm=='labels':
            loss=hard
        elif arm=='outputs':
            loss=.75*hard+.25*soft
        elif arm=='self_only':
            loss=soft+geo
        else:
            loss=.75*hard+.25*soft+geo
        return loss,torch.stack([loss,hard,soft,geo]).detach()
