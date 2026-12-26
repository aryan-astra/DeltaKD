"""Audit split separation, file links and every reported accuracy from saved decisions."""
import csv
from pathlib import Path
import numpy as np
from features import ROOT,OUT,SETS,js
from second import verify_lock
from items import save,sha
from fresh import components,old_items,sig


def audit_inputs():
    verify_lock()
    manifest=js(ROOT/'manifest.json')
    assert manifest['inputs']==sha(ROOT/'holdout.json')
    assert manifest['key']==sha(ROOT/'gold.json')
    seen=set(map(sig,old_items()))
    counts={}
    for name in ['holdout','confirm']:
        rows=js(ROOT/(name+'.json'))
        total=0
        for r in rows:
            keys=[sig(v) for v in components(r)]
            assert len(keys)==(1 if r['task'] in SETS['sst2'] else 2)
            for key in keys:
                assert key and key not in seen
                seen.add(key)
                total+=1
        counts[name]=total
    inputs={}
    for part in ['train','dev','holdout','confirm']:
        items=js(ROOT/(part+'.json'))
        for role in ['student','teacher']:
            filename=ROOT/(part+'_'+role+'.npz')
            meta=js(filename.with_suffix('.json'))
            assert meta['input']==sha(ROOT/(part+'.json'))
            assert meta['n']==len(items)
            assert meta['output']==sha(filename)
            inputs[str(filename)]=meta['output']
    return counts,inputs


def mask(group,d):
    if group=='all':
        return np.ones(len(d),bool)
    if group in ('sentiment','sst2'):
        return np.isin(d,SETS['sst2'])
    if group in ('paraphrase','question_pairs'):
        return np.isin(d,SETS['qqp'])
    assert group in d
    return d==group


def audit_metrics(confirm):
    key='key' if confirm else 'gold'
    y=np.array(js(ROOT/(key+'.json')))
    assert len(y)==1920 and set(y)=={0,1}
    prefix='confirm_' if confirm else ''
    predictions='confirmation_scores' if confirm else 'predictions'
    values={}
    with np.load(OUT/(predictions+'.npz')) as f:
        keep=~f['calibration'] if confirm else np.ones(len(y),bool)
        domain=f['group' if confirm else 'domain'][keep]
        hits={k:(f[k][keep]>0)==y[:,None] for k in f.files
              if k not in ('calibration','domain','group')}
        assert all(v.shape==(1920,20) for v in hits.values())
        assert len(set(domain))==6
        if confirm:
            assert keep.sum()==1920 and (~keep).sum()==768
            for g in np.unique(domain):
                assert ((f['group']==g)&~keep).sum()==128
    def tag(r,field):
        return r.get('mode','')+('_' if confirm else '')+r[field]
    with (OUT/(prefix+'results.csv')).open() as fp:
        for r in csv.DictReader(fp):
            g=r['group']
            ix=mask(g,domain)
            assert ix.sum()==int(r['n'])==2*y[ix].sum()
            name=tag(r,'method')
            vector=hits[name][ix].mean(0)
            assert abs(vector.mean()-float(r['accuracy']))<1e-12
            values[g,name]=vector
    assert len(values)==9*len(hits)
    checked=set()
    with (OUT/(prefix+'draws.csv')).open() as fp:
        for r in csv.DictReader(fp):
            key=r['group'],tag(r,'method')
            j=int(r['draw'])
            assert 0<=j<20 and (key,j) not in checked
            checked.add((key,j))
            assert abs(values[key][j]-float(r['accuracy']))<1e-12
    assert len(checked)==len(values)*20
    file='confirm_deltas.csv' if confirm else 'intervals.csv'
    with (OUT/file).open() as fp:
        for r in csv.DictReader(fp):
            name=tag(r,'method') if confirm else 'proposed'
            a=values[r['group'],name]
            b=values[r['group'],tag(r,'control')]
            assert abs((a-b).mean()-float(r['delta']))<1e-12
            assert (a>b).sum()==int(r['wins'])
            assert (a<b).sum()==int(r['losses'])
    return len(checked)


def main():
    counts,inputs=audit_inputs()
    totals=[audit_metrics(c) for c in (False,True)]
    live=js(OUT/'live.json')
    assert sha('student.npz')==live['sha']
    assert sha('calibrated.npz')==js(OUT/'calibrated.json')['sha']
    with np.load(OUT/'confirmation_scores.npz') as f:
        i=np.array(live['ix'])
        assert len(np.unique(i))==192 and not f['calibration'][i].any()
        ref=f['fixed_task_rule'][i,0]
        assert int(((ref>0)!=(np.array(live['live'])>0)).sum())==live['changes']
    report=dict(unique_new_components=counts,feature_hashes=inputs,verified_draw_rows=totals,
                live_changes=live['changes'],live_examples=len(i),status='passed')
    print(report)
    save(OUT/'audit.json',report)


if __name__=='__main__':
    main()
