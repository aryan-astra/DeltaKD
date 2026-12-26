"""Demonstrate a conditional linear identity, distinct from residual correction."""
import numpy as np

from capture import load_model
from fit3 import RUN, design, teacher_targets
from features import ROOT, js, read, REG
from items import save


def main():
    net, _ = load_model('teacher')
    v = net.lm_head.weight[[9454,2753]].double().detach().cpu().numpy()
    v = v[0] - v[1]
    del net
    s0,_ = read('source','student')
    s1,_ = read('adapt','student')
    t0,l0 = read('source','teacher')
    t1,l1 = read('adapt','teacher')
    groups = np.array(['source']*len(s0)+[r['task'] for r in js(ROOT/'adapt.json')])
    x = design(np.concatenate([s0,s1]), groups, 'one')
    h = np.concatenate([t0,t1])[:,:,-1,:]
    diff = h[:,0]-h[:,1]
    for g in np.unique(groups):
        m = groups==g
        diff[m] = (diff[m]-diff[m].mean(0))/(diff[m]@v).std()
    target = teacher_targets(np.concatenate([l0,l1]),groups)[:,0]
    transform = np.linalg.solve(x @ x.T+REG*np.eye(len(x)),x).T
    full = transform @ diff
    folded = full @ v
    plain = transform @ (diff @ v)
    stored = transform @ target
    relative = np.linalg.norm(folded-plain)/np.linalg.norm(plain)
    report = dict(full_shape=full.shape, compact_shape=plain.shape,
                  direct_difference=float(np.abs(plain-folded).max()),
                  relative_error=float(relative),
                  vs_recorded_logits=float(np.linalg.norm(stored-folded)/np.linalg.norm(stored)))
    assert relative < 1e-10
    print(report)
    save(RUN/'identity.json', report)


if __name__ == '__main__':
    main()
