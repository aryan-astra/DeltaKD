"""Match teacher scores, then correct the remaining errors with 32 labels."""
import numpy as np
from scipy.special import expit

from features import ROOT, REG, scale, project, read, draw, js
from items import sha, save

DOMAINS = ('qqp', 'paws', 'redis')
MODES = ('one', 'two')
RUN = ROOT/'v3'


def states(h, mode):
    return h[:, 0] if mode == 'one' else h.mean(axis=1)


def direct(l, mode):
    return l[:, 0] if mode == 'one' else l[:, 0] - l[:, 1]


def standardize(a):
    return (a-a.mean(axis=0))/a.std(axis=0).clip(1e-9)


def design(h, groups, mode):
    blocks = states(h, mode)
    x = np.empty((len(h), blocks.shape[1]*blocks.shape[2]))
    for group in np.unique(groups):
        m = groups == group
        x[m] = project(blocks[m], *scale(blocks[m]))
    return x


def teacher_targets(l, groups):
    a = np.column_stack((direct(l, 'two'), expit(l[:, 0])-expit(l[:, 1])))
    for g in np.unique(groups):
        m = groups == g
        a[m] = standardize(a[m])
    return a


def correction(gram, errors, ix):
    # Each draw uses only the indicated rows for the supervised correction.
    a = gram[ix[:, :, None], ix[:, None, :]] + REG*np.eye(ix.shape[1])
    b = np.linalg.solve(a, errors[ix, None])[..., 0]
    weights = np.zeros((len(gram), len(ix)))
    weights[ix, np.arange(len(ix))[:, None]] = b
    return weights


def projected_kernel(k, inv, gram, normalize=True):
    block = inv @ gram @ inv
    mapped = block @ k
    norm = np.trace(k @ mapped)/len(k) if normalize else 1.
    assert norm > 1e-9
    # Applying the matrix to dual coefficients leaves one student readout.
    return (k @ mapped)/norm, mapped/norm


def fit(x, t, y, ix, target, groups):
    k = x @ x.T
    inv = np.linalg.solve(k+REG*np.eye(len(k)), np.eye(len(k)))
    p, prob = (inv @ target).T
    errors = y-(k @ p)[:len(y)]
    answers = np.repeat(p[:, None], len(ix), axis=1)
    coefs = dict(score=answers, probability=np.repeat(prob[:, None], len(ix), axis=1),
                 labels=correction(k, y, ix),
                 student=answers+correction(k, errors, ix))
    # Preserve all marginal distributions but destroy paired feature identity.
    rng = np.random.default_rng(8734)
    shuffled = t.copy()
    for group in np.unique(groups):
        ids = rng.permutation(np.flatnonzero(groups == group))
        shuffled[ids] = t[np.roll(ids, 1)]
    for name, features in [('feature', t), ('shuffled', shuffled), ('self', x)]:
        gram, mapping = projected_kernel(k, inv, features @ features.T)
        coefs[name] = answers + mapping @ correction(gram, errors, ix)
        if name == 'feature':
            coefs['aligned'] = mapping @ correction(gram, y, ix)
    return {name: x.T @ w for name, w in coefs.items()}


def previous(s, t, l, y, ix):
    # The two reference heads use source QQP alone to match paired_v2.
    a = states(s, 'two')
    mu, sc = scale(a)
    x = project(a, mu, sc)
    b = states(t, 'two')
    z = project(b, *scale(b))
    k = x @ x.T
    inv = np.linalg.inv(k+REG*np.eye(len(k)))
    gram, mapping = projected_kernel(k, inv, z @ z.T, normalize=False)
    old = mapping @ correction(gram, y, ix)
    score = inv @ standardize(direct(l, 'two'))
    return sc, {'previous': x.T @ old,
                'previous_score': np.repeat((x.T @ score)[:, None], len(ix), axis=1)}


def check_caches():
    for split in ('source', 'adapt', 'blind'):
        for role in ('student', 'teacher'):
            p = ROOT/f'{split}_{role}.npz'
            meta = js(p.with_suffix('.json'))
            assert sha(p) == meta['output']
            assert sha(ROOT/(split+'.json')) == meta['input']


def main():
    RUN.mkdir()
    check_caches()
    source = js(ROOT/'source.json')
    y = np.array([2*r['y'][0]-1 for r in source])
    ix = draw(1738, len(source))
    assert ix.shape == (20, 32) and len(source) == 256
    adapt = np.array([r['task'] for r in js(ROOT/'adapt.json')])
    groups = np.concatenate([np.repeat('source', len(y)), adapt])
    s0, _ = read('source', 'student')
    t0, l0 = read('source', 'teacher')
    s1, a = read('adapt', 'student')
    t1, b = read('adapt', 'teacher')
    x = np.concatenate([s0, s1])
    t = design(np.concatenate([t0, t1]), groups, 'two')
    targets = teacher_targets(np.concatenate([l0, b]), groups)
    sc, prev = previous(s0, t0, l0, y, ix)
    heads = {'draws': ix}
    for mode in MODES:
        methods = fit(design(x, groups, mode), t, y, ix, targets, groups)
        if mode == 'two':
            methods.update(prev)
        for group in DOMAINS:
            m = adapt == group
            assert m.sum() == 128
            h = states(s1[m], mode)
            mu, size = scale(h)
            raw = direct(a[m], mode)
            heads[f'{mode}.{group}.margin'] = np.array([raw.mean(), raw.std()])
            for name, w in methods.items():
                # The source center cancels when recentering on the adaptation set.
                div = sc if name.startswith('previous') else size
                linear = w/np.repeat(div, h.shape[2])[:, None]
                centered = (h-mu).reshape(len(h), -1) @ linear
                linear /= centered.std(0).clip(1e-9)
                heads[f'{mode}.{group}.{name}'] = np.vstack([linear, -mu.ravel() @ linear])
                assert np.isfinite(heads[f'{mode}.{group}.{name}']).all()
    with (RUN/'heads.npz').open('xb') as f:
        np.savez_compressed(f, **heads)
    # No held-out answer key is opened before the prediction file is locked.
    paths = ['PLAN.md', 'cohort.py', 'fit3.py', 'predict.py', 'evaluate.py', 'features.py',
             'capture.py', 'items.py', 'preload.py', ROOT/'cohort.json', RUN/'heads.npz']
    save(RUN/'fitted.json', {str(p): sha(p) for p in paths})
    print('Fitted', len(heads), 'arrays', sha(RUN/'fitted.json'))


if __name__ == '__main__':
    main()
