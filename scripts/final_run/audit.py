"""Recheck split boundaries, selected epochs, hashes and all per-item classifications."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score

from fetch import ROOT
from items import sha,save
from prefix import read
from sample import history,sig,MAIN
from train import ARMS


def table(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def main():
    for key in ('manifest','locked'):
        assert all(sha(p)==v for p,v in read(ROOT/(key+'.json')).items())
    seen=history()
    assert all(sha(p)==v for p,v in read(ROOT/'selection.json')['files'].items())
    counts={}
    for split in ('train','dev','test'):
        rows=read(ROOT/(split+'.json'))
        extra=set()
        groups=np.array([r['domain'] for r in rows])
        for r in rows:
            assert ('y' in r)==(split!='test')
            keys={sig(r[k]) for k in ('a','b')}
            assert len(keys)==2 and not seen & keys
            if r['domain']=='parade':
                extra.update(keys)
            else:
                seen.update(keys)
        assert not seen & extra
        seen.update(extra)
        counts[split]={k:int((groups==k).sum()) for k in np.unique(groups)}
        for role in ('teacher','student'):
            p=ROOT/f'{split}_{role}.npz'
            meta=read(p.with_suffix('.json'))
            assert sha(p)==meta['digest' if role=='teacher' else 'output']
            assert sha(ROOT/(split+'.json'))==meta['source' if role=='teacher' else 'input']
    yval=np.array([d['y'] for d in read(ROOT/'dev.json')])
    selection=read(ROOT/'selection.json')
    for k in ARMS:
        epochs=read(ROOT/f'{k}_epochs.json')
        steps=table(k+'_steps')
        assert len(steps)==288 and len(epochs)==2
        for j,r in enumerate(steps):
            assert int(r['step'])==j+1 and all(np.isfinite(float(v)) for v in r.values())
        for e in epochs:
            assert sha(e['checkpoint'])==e['digest']
            values=np.load(ROOT/f"{k}_{e['epoch']}_dev.npy")
            assert ((values>0)==yval).mean()==e['accuracy']
        assert max(epochs,key=lambda e:e['accuracy'])==selection['models'][k]
    assert max(ARMS[:3],key=lambda k:selection['models'][k]['accuracy'])==selection['winner']
    assert sha('student.safetensors')==selection['models'][selection['winner']]['digest']
    rows=read(ROOT/'test.json')
    y=np.array(read(ROOT/'key.json'))
    with np.load(ROOT/'predictions.npz') as f:
        s=dict(f)
    s['export']=np.load(ROOT/'export.npy')
    assert len(y)==len(rows)
    data=table('decisions')
    assert len(data)==len(y)
    for i,r in enumerate(data):
        assert int(r['idx'])==rows[i]['idx'] and int(r['gold'])==y[i]
        assert r['domain']==groups[i]
        assert all(int(r[k])==int(v[i]>0) for k,v in s.items())
    scores={}
    for r in table('classification'):
        g,k=r['group'],r['model']
        m=groups==g if g!='core' else np.isin(groups,MAIN)
        v=s[k][m]
        target=y[m]
        assert int(r['n'])==len(v)
        assert int(r['correct'])==((v>0)==target).sum()
        metrics=dict(accuracy=((v>0)==target).mean(),f1=f1_score(target,v>0),
               auc=roc_auc_score(target,v),balanced=balanced_accuracy_score(target,v>0))
        for name,a in metrics.items():
            assert abs(float(r[name])-a)<1e-12
        scores[g,k]=metrics['accuracy']
    assert len(scores)==5*len(s)
    for r in table('contrasts'):
        d=scores[r['group'],r['model']]-scores[r['group'],r['control']]
        assert abs(d-float(r['gain']))<1e-12
        assert float(r['low'])<=float(r['high'])
    report=dict(status='passed',counts=counts,steps=288*len(ARMS),score_rows=len(scores),
                checked_decisions=len(data)*len(s),checks=len(table('contrasts')))
    save(ROOT/'audit.json',report)
    print(report)


if __name__=='__main__':
    main()
