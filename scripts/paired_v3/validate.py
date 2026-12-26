"""Predict once with the same saved heads and a final-layer ablation. Lock before grading."""
import numpy as np

from items import save, sha
from features import ROOT, js, read, REG, project, scale
from fit3 import RUN, DOMAINS, MODES, design, standardize, teacher_targets, direct
from predict import infer
from evaluate import intervals, save_csv

PAIRS = [
    ('one_score','two_score'), ('one_score','two_previous_blend'),
    ('one_score','two_previous_score_blend'), ('one_score','last_only'),
    ('one_score','one_direct'), ('one_score','teacher'),
    ('one_score','one_feature'), ('two_feature_blend','two_student_blend'),
    ('two_feature_blend','two_shuffled_blend'), ('two_feature_blend','two_score_blend'),
    ('one_feature_blend','two_feature_blend'), ('two_feature_blend','two_previous_blend'),
    ('two_score','two_previous_score'), ('two_score','two_direct')
]


def final_layer(s, names, cal):
    x0, _ = read('source','student')
    x1, _ = read('adapt','student')
    _, l0 = read('source','teacher')
    _, l1 = read('adapt','teacher')
    groups = np.concatenate([np.repeat('source',len(x0)),cal])
    x = design(np.concatenate([x0,x1])[:,:,-1:,:], groups, 'one')
    target = teacher_targets(np.concatenate([l0,l1]), groups)[:,0]
    w = x.T @ np.linalg.solve(x@x.T+REG*np.eye(len(x)), target)
    predictions = np.empty(len(s))
    weights = {}
    for group in DOMAINS:
        m = names == group
        a = x1[cal == group,0,-1:,:]
        mu, sc = scale(a)
        width = (project(a,mu,sc) @ w).std()
        linear = w/(sc[0]*width)
        weights[group] = np.r_[linear, -mu.ravel() @ linear]
        predictions[m] = (s[m,0,-1,:]-mu) @ linear
    with (RUN/'last_only.npz').open('xb') as f:
        np.savez(f, **weights)
    return np.repeat(predictions[:,None],20,axis=1)


def predict():
    for file in ('reserve_lock', 'locked', 'fitted'):
        assert all(sha(k) == v for k,v in js(RUN/(file+'.json')).items())
    for role in ('student', 'teacher'):
        p = ROOT/f'reserved_{role}.npz'
        meta = js(p.with_suffix('.json'))
        assert meta['output'] == sha(p) and meta['input'] == sha(ROOT/'reserved.json')
    names = np.array([r['task'] for r in js(ROOT/'reserved.json')])
    cal = np.array([r['task'] for r in js(ROOT/'adapt.json')])
    s,l = read('reserved','student')
    _,t = read('reserved','teacher')
    _,b = read('adapt','teacher')
    data = {'last_only':final_layer(s, names, cal)}
    with np.load(RUN/'heads.npz') as heads:
        for group in DOMAINS:
            m = names == group
            for mode in MODES:
                for key,v in infer(s[m], l[m], group, mode, heads).items():
                    data.setdefault(mode+'_'+key, np.full((len(s),20), np.nan))[m] = v
            a = direct(b[cal==group],'two')
            teacher = (direct(t[m],'two')-a.mean())/a.std()
            data.setdefault('teacher',np.full((len(s),20),np.nan))[m] = teacher[:,None]
    assert all(np.isfinite(v).all() for v in data.values())
    with (RUN/'final_scores.npz').open('xb') as f:
        np.savez_compressed(f, domain=names, **data)
    files = ['validate.py',RUN/'reserve_lock.json',RUN/'final_scores.npz',RUN/'last_only.npz']
    save(RUN/'final_lock.json', {str(k):sha(k) for k in files})
    print('Locked', len(data), sha(RUN/'final_lock.json'), flush=True)


def evaluate():
    assert all(sha(k) == v for k,v in js(RUN/'final_lock.json').items())
    with np.load(RUN/'final_scores.npz') as f:
        d = f['domain']
        y = np.array(js(ROOT/'reserved_key.json'))
        hits = {k:((f[k] > 0) == y[:,None]).astype('d') for k in f.files if k!='domain'}
    rows, contrasts, draws = [], [], []
    for g in ('all', *DOMAINS):
        m = np.ones(len(d),bool) if g == 'all' else d==g
        assert m.sum() == 2*y[m].sum()
        for k, correct in hits.items():
            values = correct[m].mean(axis=0)
            rows.append(dict(group=g,method=k,n=int(m.sum()),accuracy=values.mean(),
                             min_draw=values.min(),max_draw=values.max()))
            for j,acc in enumerate(values):
                draws.append(dict(group=g,method=k,draw=j,accuracy=acc))
        delta = np.stack([(hits[k]-hits[c])[m] for k,c in PAIRS], axis=2)
        low, high = intervals(delta, d[m])
        for j,(k,c) in enumerate(PAIRS):
            contrasts.append(dict(group=g,method=k,control=c,delta=delta[:,:,j].mean(),
                                  low=low[j],high=high[j]))
        show = ['one_score','two_score','one_direct','two_previous_blend',
                'two_previous_score_blend','two_feature_blend','last_only','teacher']
        print(g, int(m.sum()), ' '.join(f'{k} {100*hits[k][m].mean():.3f}' for k in show))
    save_csv('validation.csv', rows)
    save_csv('differences.csv', contrasts)
    save_csv('replicates.csv', draws)
    for r in contrasts[:len(PAIRS)]:
        print(r['method'], r['control'], np.round([r[k]*100 for k in ('delta','low','high')],3))
    save(RUN/'validation.json', dict(one_prompt=bool(contrasts[0]['low']>-.02),
          n=len(d), lock=sha(RUN/'final_lock.json')))


if __name__ == '__main__':
    predict()
    evaluate()
