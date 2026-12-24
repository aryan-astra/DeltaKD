"""Independent checks against raw token IDs, fitted maps, data and optimization traces."""
import csv
import json
from collections import Counter
from pathlib import Path
import re

import numpy as np
from metrics import ROOT,OUT,write,js,ARMS,SEEDS
from items import sha,save


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def verify():
    lock=js(ROOT/'lock.json')
    for s,h in lock['files']['source'].items():
        assert sha(s)==h
    for s,h in lock['files']['data'].items():
        assert sha(ROOT/s)==h
    ext=ROOT/'replication'
    for k,v in js(ext/'inputs.json')['weights'].items():
        assert sha(OUT/(k+'_heads.npz'))==v
    seen=set()
    counts={}
    for label in ('train','dev','test','transfer','external'):
        data=js(ext/'external.json' if label=='external' else ROOT/(label+'.json'))
        for r in data:
            assert r['y'] in ([0,1],[1,0],None)
            sig=set(re.sub(r'\W','',t.partition(': ')[2].casefold())
                    for t in r['prompts'][0].splitlines()[:-1])
            assert sig and not sig&seen
            seen.update(sig)
            assert r['prompts'][0]!=r['prompts'][1]
        counts[label]=len(data)
    with np.load(ROOT/'fits'/'targets.npz') as f:
        g=f['gate']
        actual={}
        for method in ('student','teacher'):
            with np.load(ROOT/('train_'+method+'.npz')) as ref:
                correct=ref['best']==np.array([2753,9454])[f['gold']]
                actual[method]=correct.all(1)
        assert np.array_equal(g,actual['teacher']&~actual['student'])
        assert (g.sum(),g[:256].sum())==(86,47)
        assert np.all(f['permutation'][g]!=np.where(g)[0])
    timings=[]
    for seed in SEEDS:
        order=None
        for arm in ARMS:
            folder=ROOT/'fits'/f'{arm}-{seed}'
            with np.load(folder/'fit.npz') as f:
                assert f['history'].shape==(64,8) and np.isfinite(f['history']).all()
                for ep in f['order'].reshape(2,512):
                    assert np.array_equal(np.sort(ep),np.arange(512))
                if order is None:
                    order=f['order']
                assert np.array_equal(order,f['order'])
            meta=js(folder/'fit.json')
            assert sha(folder/'adapter_model.safetensors')==meta['weights']
            timings.append({k:meta[k] for k in ('arm','seed','steps','seconds','peak_mib','dev_acc','dev_both')})
    for r in read('seeds.csv'):
        if r['mode']!='raw':
            continue
        part=r['split']
        gold=np.array([[2753,9454][i] for e in js(ROOT/(part+'.json')) for i in e['y']])
        stem=r['method']+'-'+r['seed']
        pred=ROOT/'outputs'/(stem+'_'+part+'.npz') if int(r['seed']) else ROOT/(part+'_'+r['method']+'.npz')
        with np.load(pred) as z:
            good=z['best'].flatten()==gold
            np.testing.assert_allclose(good.mean(),float(r['accuracy']))
            np.testing.assert_allclose(good.reshape(-1,2).all(1).mean(),float(r['both']))
    with np.load(OUT/'direct.npz') as direct:
        for group in ('sst2','qqp'):
            with np.load(OUT/(group+'_heads.npz')) as w:
                a=direct[group+'_teacher']
                v=w['teacher_margin_32']
                scales=v@a/(a@a)
                assert np.all(scales>0)
                np.testing.assert_allclose(v,scales[:,None]*a,atol=1e-8)
    with np.load(OUT/'external_outputs.npz') as z:
        for row in read('replication.csv'):
            if row['group']!='all':
                continue
            s=z[row['mode']+'_'+row['method']][:,z['scored']]
            hit=(s>0)==z['labels'][None]
            np.testing.assert_allclose(hit.mean(),float(row['accuracy']))
        assert np.array_equal(z['frozen_teacher_direct']>0,(z['frozen_teacher_margin']>0)[:1])
    live=js(OUT/'live.json')
    times=[]
    for name in ('student','labels','hybrid'):
        a,b=[r for r in live[1:] if r['arm']==name]
        assert a['first']==b['first'] and a['second']==b['second']
        times.append(dict(method=name,examples=len(live[0]['index']),prompts=len(a['first']),
                          seconds_a=a['seconds'],seconds_b=b['seconds'],mean=(a['seconds']+b['seconds'])/2,
                          peak_mib=max(a['peak_mib'],b['peak_mib']),first=a['first_correct'],both=a['both'],
                          both_immediate_eos=a['both_terminated'],changed=a['changed']))
    write('training.csv',timings)
    write('timings.csv',times)
    data=dict(counts=counts,fits=len(timings),gpu=lock['gpu'],selection=int(g.sum()),
              first_stage_seconds=sum(r['seconds'] for r in timings),
              labels_per_task=32,rank_one_check=True,files_locked=lock['time'])
    save(OUT/'verified.json',data)
    print(data)


if __name__=='__main__':
    verify()
