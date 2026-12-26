"""Deployment check added after small, near-boundary changes in timing batches."""
import numpy as np

from fit3 import ROOT, RUN, MODES, js
from student import predict, load_model, SOURCES
from items import sha, save
from evaluate import intervals


def main():
    assert sha('projection.npz') == js(RUN/'timing.json')['sha']
    rows = js(ROOT/'reserved.json')
    assert sha(ROOT/'reserved.json') == js(RUN/'reserve_lock.json')[str(ROOT/'reserved.json')]
    model, tok = load_model('student')
    with np.load('projection.npz') as f:
        heads = dict(f)
    preds = {}
    for mode in MODES:
        preds[mode],_ = predict(model,tok,heads,rows,mode)
    with (RUN/'live_scores.npz').open('xb') as f:
        np.savez_compressed(f,**preds)
    with np.load(RUN/'final_scores.npz') as f:
        domain = f['domain']
        cached = {k:f[k+'_score'][:,0] for k in MODES}
    y = np.array(js(ROOT/'reserved_key.json'))
    correct = {k:(v>0)==y for k,v in preds.items()}
    report = {}
    for g in ('all', *SOURCES):
        m = domain==g if g!='all' else np.ones(len(y),bool)
        result = {}
        for mode in MODES:
            ix = np.flatnonzero(m & ((preds[mode]>0)!=(cached[mode]>0)))
            result[mode] = dict(accuracy=float(correct[mode][m].mean()),changed=ix.tolist(),
                 n=int(m.sum()), correct=int(correct[mode][m].sum()))
        report[g] = result
        print(g, [(k,v['correct'],len(v['changed'])) for k,v in result.items()])
    delta = correct['one'].astype(float)-correct['two']
    lo,hi = intervals(delta[:,None,None],domain)
    report['comparison'] = dict(delta=float(delta.mean()),low=float(lo[0]),high=float(hi[0]))
    print(report['comparison'])
    save(RUN/'live_check.json',report)


if __name__=='__main__':
    main()
