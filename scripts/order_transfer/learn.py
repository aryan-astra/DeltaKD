"""Fit and select on training and validation only. Lock before grading."""
import time
import numpy as np
from signals import (adjust, bias, labels, load, normalize,
                     outcome, solve, target)

GRID = [(1., .03), (4., .03), (8., .15), (16., .5), (4., .5)]
SEED = 4217


def features(split):
    x, l = load(split)
    return np.concatenate([x, l[...,None]], axis=-1), l


def project(x, logits):
    """Transfer the reproducible part of a model's internal answer preferences.

    On alternate halves learn which attention signals predict that model's
    score in the other three cyclic orders. No question predicts its own
    training target with a probe fitted to that question.
    """
    avg = target(logits)
    answer = np.empty_like(avg)
    strength = np.empty(len(x), dtype='f')
    for fold in (0, 1):
        fit = np.arange(len(x)) % 2 == fold
        train, b, s = normalize(x[fit])
        train = train.reshape(-1, train.shape[-1])
        val = adjust(x[~fit], b)/s
        a = adjust(logits[fit], bias(logits[fit]))
        other = ((a.sum(1,keepdims=True)-a)/3).ravel()
        gram = (train.T @ train)/len(train)
        rhs = (train.T @ other)/len(train)
        w = np.linalg.solve(gram.astype('d')+.15*np.eye(len(rhs)),rhs).astype('f')
        predicted = val@w
        answer[~fit] = predicted.mean(1)
        energy = predicted.mean(1).var(1)
        noise = predicted.var(1).mean(1)
        strength[~fit] = energy / (energy + noise + 1e-6)
    aligned = target(answer[:,None])
    return aligned, strength, avg


def targets(x, l, h, t):
    a, confidence, avg = project(h, t)
    self_a, self_c, self_avg = project(x[...,:-1], l)
    gold = np.eye(4,dtype='f')[labels('train')]-.25
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(a))
    # Rotate the rows of a random ordering, keeping a matched distribution.
    swaps = np.empty_like(order)
    swaps[order] = np.roll(order, 1)
    primary = a * (.25 + confidence[:,None])
    sy = self_a * (.25 + self_c[:,None])
    one = adjust(t,bias(t))[:,:1]
    return {
        'aligned': primary,
        'unweighted': a,
        'self_aligned': sy,
        'shuffled': primary[swaps],
        'labels': gold,
        'self_scores': self_avg,
        'teacher_scores': avg,
        'teacher_once': target(one),
        'teacher_vote': (avg.argmax(1)[:,None]==np.arange(4)).astype('f')-.25,
        'mixed': (.5*avg+.5*a),
        'combined': target(primary[:,None])+target(gold[:,None]),
    }


def choose(x, ys, v, y):
    # Every comparator receives the same grid and selection rule.
    trials=[]
    for gamma, ridge in GRID:
        w = solve(x,ys,gamma,ridge)
        s = v @ w
        met = np.stack([outcome(a,y) for a in s.transpose(3,0,1,2)])
        trials.append((w,met))
        print(gamma,ridge,np.round(100*met[:,:2],2).tolist(),flush=True)
    matrix = np.stack([m for _,m in trials])
    ix = (matrix[:,:,0]+matrix[:,:,1]).argmax(0)
    best = np.stack([trials[k][0][:,j] for j,k in enumerate(ix)],axis=1)
    return best,ix,matrix


def fit():
    start=time.monotonic()
    x,l = features('train')
    v,d = features('validation')
    h,t = load('train','teacher')
    y = labels('validation')
    Y = targets(x,l,h,t)
    print('target order',list(Y), flush=True)
    del h
    g,b,sd=normalize(x)
    v=adjust(v,b)/sd
    w,ix,dev = choose(g,np.stack(list(Y.values()),-1),v,y)
    print('Selected')
    for j,name in enumerate(Y):
        print(name,GRID[ix[j]],np.round(100*dev[ix[j],j],2))
    return dict(w=w,b=b,sd=sd,names=np.array(list(Y)),ix=ix,
                dev=dev,grid=np.array(GRID),seconds=np.array(time.monotonic()-start)),Y,g,v


if __name__=='__main__':
    fit()
