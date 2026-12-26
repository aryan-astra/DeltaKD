"""Independently check all result tables, locked hashes and split separation."""
import csv
from pathlib import Path
import numpy as np

from features import js, ROOT
from fit3 import check_caches, RUN, DOMAINS
from fresh import components, old_items, sig
from items import save, sha


def audit_tables(scores, key, rows, trials, deltas):
    y = np.array(js(ROOT/(key+'.json')))
    with np.load(RUN/(scores+'.npz')) as f:
        groups = f['domain']
        correct = {k:(f[k]>0)==y[:,None] for k in f.files if k!='domain'}
    vector = {}
    with (RUN/(rows+'.csv')).open() as f:
        for r in csv.DictReader(f):
            g, method = r['group'], r['method']
            ix = groups==g if g!='all' else np.ones(len(groups),bool)
            assert ix.sum()==int(r['n'])==2*y[ix].sum()
            a = correct[method][ix].mean(axis=0)
            assert abs(a.mean()-float(r['accuracy']))<1e-12
            vector[g,method] = a
    assert len(vector) == 4*len(correct)
    checked = set()
    with (RUN/(trials+'.csv')).open() as f:
        for r in csv.DictReader(f):
            g,k,j = r['group'],r['method'],int(r['draw'])
            assert 0<=j<20 and (g,k,j) not in checked
            checked.add((g,k,j))
            assert abs(vector[g,k][j]-float(r['accuracy']))<1e-12
    assert len(checked)==20*len(vector)
    with (RUN/(deltas+'.csv')).open() as f:
        for r in csv.DictReader(f):
            g,k,c = r['group'],r['method'],r['control']
            assert abs((vector[g,k]-vector[g,c]).mean()-float(r['delta']))<1e-12
            assert float(r['low'])<=float(r['high'])
    return dict(items=len(y),methods=len(correct),summary_rows=len(vector),draw_rows=len(checked))


def main():
    check_caches()
    for k in ('fitted', 'locked','reserve_lock','final_lock'):
        for p,digest in js(RUN/(k+'.json')).items():
            assert sha(p)==digest, p
    for role in ('student','teacher'):
        meta = js(ROOT/f'reserved_{role}.json')
        assert meta['input']==sha(ROOT/'reserved.json')
        assert meta['output']==sha(ROOT/f'reserved_{role}.npz')
    seen = set(map(sig,old_items()))
    for k in ('holdout','prior'):
        for r in js(ROOT/(k+'.json')):
            seen.update(map(sig,components(r)))
    counts = {}
    for k in ('adapt','blind','reserved'):
        data = js(ROOT/(k+'.json'))
        assert set(r['task'] for r in data)==set(DOMAINS)
        for r in data:
            assert 'y' not in r
            parts = list(map(sig,components(r)))
            assert len(set(parts))==2 and not set(parts)&seen
            seen.update(parts)
        counts[k] = len(data)
    stats = audit_tables('predictions','answers','accuracy','draws','comparisons')
    other = audit_tables('final_scores','reserved_key','validation','replicates','differences')
    t = js(RUN/'timing.json')
    assert t['sha']==sha('projection.npz')
    ids = np.asarray(t['indices'])
    with np.load(RUN/'final_scores.npz') as f:
        assert len(set(ids))==192
        for g in DOMAINS:
            assert (f['domain'][ids]==g).sum()==64
        for mode in ('one','two'):
            ref = f[mode+'_score'][ids,0]
            a = np.array(t[mode]['predictions'])
            assert (a.shape==(6,192)) and np.isfinite(a).all()
            assert ((a>0)!=(ref>0)).sum(1).tolist()==t[mode]['flips']
            assert t[mode]['cached_changes']==0
    report = dict(status='passed', unique_new_pairs=counts, first=stats, reserved=other)
    save(RUN/'audit.json',report)
    print(report)


if __name__ == '__main__':
    main()
