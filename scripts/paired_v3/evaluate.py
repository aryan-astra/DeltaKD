"""Prespecified paired contrasts on three balanced sources."""
import csv
import numpy as np
from scipy.stats import rankdata

from features import ROOT, js
from fit3 import DOMAINS, RUN
from items import sha, save

FEATURE = 'two_feature_blend'
ONE = 'one_feature_blend'
CONTROL = 'two_student_blend'
PAIRS = [(FEATURE, k) for k in [CONTROL, 'two_score_blend', 'two_shuffled_blend',
         'two_probability_blend', 'two_self_blend', 'two_previous_blend',
         'two_previous_score_blend', 'two_direct', 'teacher']]
PAIRS += [(ONE, k) for k in [FEATURE, 'one_student_blend', 'one_score_blend',
          'one_shuffled_blend', 'two_previous_blend','two_previous_score_blend',
          'one_direct', 'teacher']]
PAIRS += [('two_score_blend', 'two_previous_score_blend'),
          ('one_score_blend', 'two_score_blend'),
          ('two_feature','two_student'), ('one_feature','one_student')]


def save_csv(name, rows):
    with (RUN/name).open('x',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def intervals(x, domain):
    # Label draws refer to the same QQP fits for all sources.
    rng = np.random.default_rng(741901)
    n, draws, contrasts = x.shape
    estimates = np.zeros((10000, contrasts))
    for start in range(0, 10000, 250):
        w = rng.multinomial(draws, np.full(draws, 1/draws), size=250)/draws
        for g in np.unique(domain):
            a = x[domain == g]
            count = rng.multinomial(len(a), np.full(len(a), 1/len(a)), size=250)
            sums = count @ a.reshape(len(a), -1)
            estimates[start:start+250] += (sums.reshape(250, draws, -1)*w[:,:,None]).sum(1)
    return np.quantile(estimates/n, [.025, .975], axis=0)


def main():
    for f in ('locked', 'fitted'):
        assert all(sha(k) == v for k,v in js(RUN/(f+'.json')).items())
    cohort = js(ROOT/'cohort.json')
    for k,v in cohort['files'].items():
        assert sha(ROOT/(k+'.json')) == v
    with np.load(RUN/'predictions.npz') as archive:
        domain = archive['domain']
        scores = {k:archive[k] for k in archive.files if k != 'domain'}
    y = np.array(js(ROOT/'answers.json'), dtype=bool)
    assert len(y) == len(domain) == 3*cohort['per_source']
    hits = {k:((v>0) == y[:,None]).astype('d') for k,v in scores.items()}
    results, contrasts, draws = [], [], []
    for group in ('all', *DOMAINS):
        m = domain == group if group != 'all' else np.ones(len(domain), bool)
        n = int(m.sum())
        assert n == 2*y[m].sum()
        for key,v in hits.items():
            a = v[m].mean(0)
            raw = scores[key][m]
            pos = y[m]
            r = rankdata(raw, axis=0)
            size = int(pos.sum())
            auc = (r[pos].sum(0)-size*(size+1)/2)/(size*size)
            results.append(dict(group=group, method=key, n=n, accuracy=a.mean(),
                                auc=auc.mean(), positive_rate=(raw>0).mean(),
                                recall=v[m][pos].mean(), specificity=v[m][~pos].mean(),
                                smallest=a.min(), largest=a.max()))
            for j,acc in enumerate(a):
                draws.append(dict(group=group, method=key, draw=j, accuracy=acc))
        delta = np.stack([(hits[k]-hits[c])[m] for k,c in PAIRS], axis=2)
        low, high = intervals(delta, domain[m])
        for j,(k,c) in enumerate(PAIRS):
            diff = delta[:,:,j].mean(0)
            contrasts.append(dict(group=group, method=k, control=c, delta=diff.mean(),
                                  low=low[j], high=high[j], wins=int((diff>0).sum()),
                                  losses=int((diff<0).sum())))
        print(group, n, {k:round(100*v[m].mean(), 3) for k,v in hits.items()
              if k == 'teacher' or k.endswith('_blend') or k.endswith('direct')}, flush=True)
    save_csv('accuracy.csv', results)
    save_csv('comparisons.csv', contrasts)
    save_csv('draws.csv', draws)
    stats = {(r['method'], r['control']):r['low'] for r in contrasts if r['group']=='all'}
    for r in contrasts[:len(PAIRS)]:
        print(r['method'], r['control'], np.round([r[k]*100 for k in ('delta','low','high')], 3))
    save(RUN/'decisions.json', dict(lock=sha(RUN/'locked.json'),
        primary=bool(stats[FEATURE,CONTROL] > 0),
        increment=all(stats[FEATURE,c] > 0 for c in [CONTROL,'two_score_blend','two_shuffled_blend']),
        one_prompt=bool(stats[ONE,FEATURE] > -.02)))


if __name__ == '__main__':
    main()
