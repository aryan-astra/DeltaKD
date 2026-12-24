"""Recompute aggregate scores from choices and validate restricted experiment artifacts."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from data import ROOT, digest, save
from freeze import inputs
from grade import export


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def js(name):
    return json.loads((ROOT/name).read_text())


def evaluate(name, filename, table):
    rows=js(name+'.json')
    gold=np.array([r['label'] for r in rows])
    sums=[]
    with np.load(ROOT/filename) as p:
        assert np.array_equal(gold,p['y'])
        if name=='test':
            assert all(v==r['uid'] for v,r in zip(p['uids'],rows,strict=True))
        for r in read(table):
            method=r['method']
            if r.get('cohort','all')!='all' or method.startswith('budget_'):
                continue
            x=p[method]
            assert x.shape==(len(rows),4,4)
            response=x.argmax(-1)
            hits=response==gold[:,None]
            repeats=np.ptp(response,axis=1)==0
            np.testing.assert_allclose(hits.mean(),float(r['accuracy']),atol=1e-10)
            if method!='four_calls':
                np.testing.assert_allclose((hits.sum(1)==4).mean(),float(r['robust']),atol=1e-10)
                np.testing.assert_allclose(repeats.mean(),float(r['consistent']),atol=1e-10)
            if method in ['raw','centered','aligned','self_scores','labels','fixed_aligned','fixed_labels']:
                sums.append(dict(split=name,method=method,questions=len(rows),correct=int(hits.sum()),
                                 presentations=hits.size,all_correct=int(hits.all(1).sum()),
                                 stable=int(repeats.sum()),stable_wrong=int((repeats&~hits[:,0]).sum())))
    return sums


def main():
    assert inputs()==js('lock.json')['files']
    assert js('decisions.json')['lock']==digest(ROOT/'lock.json')
    assert js('replica_lock.json')['original']==digest(ROOT/'lock.json')
    questions=set()
    for part in ('train','validation','test','replica'):
        data=js(part+'.json')
        for r in data:
            assert r['uid'] not in questions and 0<=r['label']<4
            questions.add(r['uid'])
        for role in (['student','teacher'] if part=='train' else ['student']):
            path=ROOT/(part+'_'+role+'.npz')
            assert digest(path)==js(path.stem+'.json')['output']
            if path.with_name(path.name+'.part0').exists():
                h=hashlib.sha256()
                for file in sorted(ROOT.glob(path.name+'.part*')):
                    h.update(file.read_bytes())
                assert h.hexdigest()==digest(path)
    res=evaluate('test','scores.npz','scores.csv') + evaluate(
        'replica','replica_outputs.npz','replica_scores.csv')
    export('question_counts.csv',res)
    trials=js('live.json')['runs']
    live=[]
    for k in ['four','aligned','centered']:
        a,b=[r for r in trials if r['method']==k]
        assert a['calls']==b['calls'] and a['choice']==b['choice']
        live.append(dict(method=k,run1=a['seconds'],run2=b['seconds'],
                         seconds=(a['seconds']+b['seconds'])/2, count=len(a['choice']),
                         calls=sum(a['calls']),correct=a['correct'],vs_four=a['changed'],
                         vs_replay=a['replay_delta'],peak_mib=max(a['peak_mib'],b['peak_mib'])))
    export('timings.csv',live)
    assert len(read('scarce.csv'))==120
    for split in ('test','replica'):
        with np.load(ROOT/(split+'_scarce.npz')) as z:
            y=np.array([r['label'] for r in js(split+'.json')])
            right=z['scores'].argmax(2)==y[:,None,None]
            stats=[r for r in read('scarce.csv') if r['split']==split]
            np.testing.assert_allclose(right.mean((0,1)),[float(r['accuracy']) for r in stats])
            np.testing.assert_allclose(right.all(1).mean(0),[float(r['robust']) for r in stats])
    print(len(questions),'unique stems, verified predictions, four-order outcomes and live repetitions')
    print(live)
    print('Full / aligned elapsed',live[0]['seconds']/live[1]['seconds'])


if __name__=='__main__':
    main()
