"""Feature transforms. Data axes are question, rotation, original option and feature."""
import json
import numpy as np
from data import ROOT, digest


def centered(a):
    return a - a.mean(axis=2,keepdims=True)


def load(split, role='student'):
    path = ROOT/(split+'_'+role+'.npz')
    meta = json.loads(path.with_suffix('.json').read_text())
    source = ROOT/(split+'.json')
    if meta['input']!=digest(source) or meta['output']!=digest(path):
        raise ValueError('Feature cache changed')
    with np.load(path) as z:
        a = z['x'].astype('f')
        scores = centered(z['logits'])
    return centered(a.reshape(*a.shape[:3],-1)), scores


def labels(split):
    rows = json.loads((ROOT/(split+'.json')).read_text())
    return np.array([r['label'] for r in rows])


def bias(x):
    """Mean over training instances, indexed by physical slot."""
    return np.mean([np.roll(x[:,r].mean(0),-r,axis=0) for r in range(x.shape[1])],axis=0)


def adjust(x, b):
    return x-np.stack([np.roll(b,r,axis=0) for r in range(x.shape[1])])


def outcome(a,y):
    ok = a.argmax(2)==y[:,None]
    agree = (a.argmax(2)==a.argmax(2)[:,:1]).all(1)
    return np.array([ok.mean(),ok.all(1).mean(),agree.mean(),(a.mean(1).argmax(1)==y).mean()])


def target(a):
    y = centered(a).mean(1)
    return y / np.maximum(1e-5,y.std())


def normalize(train):
    b = bias(train)
    x = adjust(train,b)
    s = x.std(axis=(0,1,2)).clip(.001)
    return x/s,b,s


def solve(x,y,penalty,reg,weight=None):
    """Ridge on mean evidence with a penalty on within-question score variation."""
    n = x.shape[0]
    a = x.mean(1)
    y = y.reshape(n,4,-1)
    var = (x-a[:,None])/x.shape[1]**.5
    if weight is not None:
        w = np.sqrt(weight.astype('f'))[:,None,None]
        a = a*w
        y = y*w
        var = var*w[:,None]
    a = a.reshape(n*4,-1)
    var = var.reshape(n*4*x.shape[1],-1)
    cov = (a.T@a + penalty*(var.T@var))/(n*4)
    rhs = (a.T@y.reshape(n*4,-1))/(n*4)
    return np.linalg.solve(cov.astype('d')+reg*np.eye(cov.shape[0]),rhs).astype('f')
