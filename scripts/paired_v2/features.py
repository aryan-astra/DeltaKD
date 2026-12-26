"""Linear student classifiers transferred from matched changes in frozen teacher states."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path('results')
OUT=ROOT/'v2'
TASKS=('sst2','qqp')
SETS={'sst2':['amazon','yelp','dynasent'],'qqp':['qqp','paws','redis']}
FEATURES=('last_diff','last_mean','last_both','stack_diff','stack_mean','stack_both')
MAIN=('aligned','orthogonal','residual')
ARMS=MAIN+('student','self','score','random','random_orthogonal','random_residual','score_label')
REG=.5


def write(name,data):
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def js(name):
    return json.loads(Path(name).read_text())


def read(split,role):
    path=ROOT/(split+'_'+role+'.npz')
    with np.load(path) as f:
        h=f['h'].astype('d')
        l=f['logits'].astype('d')
    assert len(h)==len(l) and np.isfinite(h).all() and np.isfinite(l).all()
    return h,l[:,:,1]-l[:,:,0]


def raw_blocks(x,config):
    scope,which=config.split('_')
    if scope=='last':
        x=x[:,:,-1:,:]
    delta=x[:,0]-x[:,1]
    mean=x.mean(1)
    if which=='diff':
        return delta
    if which=='mean':
        return mean
    return np.concatenate((delta,mean),1)


def scale(x):
    mu=x.mean(0)
    z=x-mu
    rms=np.sqrt(np.square(z).sum(-1).mean(0))
    return mu,rms.clip(1e-9)*np.sqrt(x.shape[1])


def project(x,mu,sc):
    return ((x-mu)/sc[None,:,None]).reshape(len(x),-1)


def draw(seed,n):
    return np.stack([np.random.default_rng(seed+100+i).permutation(n)[:32] for i in range(20)])


def dual(gram,y,ix):
    n=len(ix[0])
    A=gram[ix[:,:,None],ix[:,None,:]]+REG*np.eye(n)
    compact=np.linalg.solve(A,(2*y[ix]-1)[...,None])[...,0]
    coef=np.zeros((len(gram),len(ix)))
    coef[ix,np.arange(len(ix))[:,None]]=compact
    return coef


def polar(s,t,alpha):
    # Compact SVD of S.T @ T via training-set eigenspaces.
    def factors(x):
        a,u=np.linalg.eigh(x@x.T)
        keep=a>1e-10*a.max()
        return np.sqrt(a[keep]),u[:,keep]
    ds,us=factors(s)
    dt,ut=factors(t)
    core=ds[:,None]*(us.T@ut)*dt[None,:]
    a,v,bt=np.linalg.svd(core,full_matrices=False)
    keep=v>v.max()*1e-5
    return (us/ds)@a[:,keep]@(bt[keep]@(dt[:,None]*(ut.T@alpha)))


def fit(s,t,margins,y,ix,seed):
    # Return dual coefficients in the student's space. All projections and
    # score targets are estimated using the training pool only.
    k=s@s.T
    inv=np.linalg.inv(k+REG*np.eye(len(k)))
    orig=t@t.T
    answer=margins[:,0]-margins[:,1]
    score=(answer-answer.mean())/max(answer.std(),1e-9)
    perm=np.random.default_rng(seed).permutation(len(k))
    shuffled=np.arange(len(k))
    shuffled[perm]=np.roll(perm,1)
    p=inv@score
    out={'student':dual(k,y,ix),'score':np.repeat(p[:,None],len(ix),axis=1)}
    def projected(gram):
        block=inv@gram@inv
        g=k@block@k
        return block@k@dual(g,y,ix)
    out['aligned']=projected(orig)
    out['self']=projected(k)
    out['random']=projected(orig[np.ix_(shuffled,shuffled)])
    out['orthogonal']=polar(s,t,dual(orig,y,ix))
    tp=t[shuffled]
    out['random_orthogonal']=polar(s,tp,dual(tp@tp.T,y,ix))
    # Remove all linear components explained by both teacher reply margins.
    z=np.column_stack((np.ones(len(k)),margins))
    res=t-z@np.linalg.lstsq(z,t,rcond=1e-10)[0]
    assert np.abs(res.T@z).max()<1e-7
    unit=np.outer(p,p)/np.square(k@p).mean()
    out['score_label']=unit@k@dual(k@unit@k,y,ix)
    for name,r in [('residual',res),('random_residual',res[shuffled])]:
        w=inv@r
        q=w@w.T
        q/=np.diag(k@q@k).mean()
        mixture=.75*unit+.25*q
        out[name]=mixture@k@dual(k@mixture@k,y,ix)
    assert set(out)==set(ARMS)
    return out


def folds(h,config):
    blocks=raw_blocks(h,config)
    mu,sc=scale(blocks)
    return project(blocks,mu,sc),mu,sc


def compress(w,mu,sc):
    # Fold centering and block scaling into one affine readout per draw.
    linear=w.reshape(len(mu),mu.shape[1],-1)/sc[:,None,None]
    linear=linear.reshape(-1,w.shape[1])
    return np.vstack((linear,-mu.ravel()@linear))


def apply(h,config,w):
    v=raw_blocks(h,config).reshape(len(h),-1)
    return v@w[:-1]+w[-1]
