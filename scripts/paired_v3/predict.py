"""Write held-out predictions without consulting the evaluation key."""
import numpy as np

from features import ROOT, read, js
from fit3 import RUN, DOMAINS, MODES, states, direct
from items import save, sha


def infer(h, margins, group, mode, heads):
    prefix = mode+'.'+group+'.'
    raw = direct(margins, mode)
    mu, std = heads[prefix+'margin']
    independent = (raw-mu)/std
    block = states(h, mode).reshape(len(h), -1)
    scores = {'direct': np.tile(independent[:, None], (1, 20))}
    for key in heads:
        if not key.startswith(prefix) or key.endswith('.margin'):
            continue
        name = key.split('.')[-1]
        w = heads[key]
        values = block @ w[:-1] + w[-1]
        scores[name] = values
        scores[name+'_blend'] = .5*(values+independent[:, None])
    return scores


def main():
    assert all(sha(k) == v for k,v in js(RUN/'fitted.json').items())
    names = np.array([r['task'] for r in js(ROOT/'blind.json')])
    cal = np.array([r['task'] for r in js(ROOT/'adapt.json')])
    s,l = read('blind', 'student')
    _,t = read('blind', 'teacher')
    _,b = read('adapt', 'teacher')
    results = {}
    with np.load(RUN/'heads.npz') as heads:
        for domain in DOMAINS:
            m = names == domain
            for mode in MODES:
                out = infer(s[m], l[m], domain, mode, heads)
                for method,values in out.items():
                    key = mode+'_'+method
                    results.setdefault(key, np.full((len(names),20), np.nan))[m] = values
            ref = direct(b[cal == domain], 'two')
            teacher = (direct(t[m], 'two')-ref.mean())/ref.std()
            results.setdefault('teacher', np.full((len(names),20), np.nan))[m] = teacher[:,None]
    assert all(np.isfinite(v).all() for v in results.values())
    with (RUN/'predictions.npz').open('xb') as f:
        np.savez_compressed(f, domain=names, **results)
    save(RUN/'locked.json', {str(k):sha(k) for k in [RUN/'predictions.npz', RUN/'fitted.json']})
    print('Locked', len(results), 'outputs', sha(RUN/'locked.json'))


if __name__ == '__main__':
    main()
