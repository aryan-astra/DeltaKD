"""Export and replay the two supplementary blends for six known source distributions."""
import argparse
from pathlib import Path
import numpy as np

from features import ROOT,OUT,SETS,apply,js
from items import encode,prompt,save,sha

FILE=Path('calibrated.npz')
SOURCES={source:k for k,v in SETS.items() for source in v}
METHODS=('blend','score_blend')
CONFIG={'sst2':'last_diff','qqp':'stack_mean'}


def predict(bundle,domain,h,logits):
    task=SOURCES[domain]
    values=apply(h.astype('d'),CONFIG[task],bundle['weights_'+task])
    raw=logits.astype('d')
    margin=raw[:,:,1]-raw[:,:,0]
    a=np.column_stack((values,margin[:,0]-margin[:,1]))
    mean,scale=bundle[domain]
    z=(a-mean)/scale
    return .5*(z[:,:2]+z[:,2:])


def export():
    rows=js(ROOT/'confirm.json')
    domain=np.array([r['task'] for r in rows])
    cal=np.array([r['calibration'] for r in rows])
    bundle={}
    with np.load(ROOT/'confirm_student.npz') as f:
        h=f['h']
        logits=f['logits']
    for task in SETS:
        # Draw zero was fixed in advance. Use the same inputs for both projections.
        with np.load(OUT/(task+'_fits.npz')) as w:
            keys=('old','old_score') if task=='sst2' else ('proposed','matched_score')
            bundle['weights_'+task]=np.column_stack([w[k][:,0] for k in keys]).astype('f')
    for source,task in SOURCES.items():
        ix=(domain==source)&cal
        assert ix.sum()==128
        raw=logits[ix].astype('d')
        margin=raw[:,:,1]-raw[:,:,0]
        aligned=apply(h[ix].astype('d'),CONFIG[task],bundle['weights_'+task])
        ref=np.column_stack((aligned,margin[:,0]-margin[:,1]))
        bundle[source]=np.stack((ref.mean(0),ref.std(0).clip(1e-9)))
    with FILE.open('xb') as f:
        np.savez(f,**bundle)
    # Verify only after export. No evaluation labels enter the export.
    all_scores=np.full((len(h),2),np.nan)
    with np.load(FILE) as weights:
        for source in SOURCES:
            ix=domain==source
            all_scores[ix]=predict(weights,source,h[ix],logits[ix])
    assert np.isfinite(all_scores).all()
    with np.load(OUT/'confirmation_scores.npz') as f:
        reference=np.column_stack([f['centered_'+k][:,0] for k in METHODS])
    changes=((reference>0)!=(all_scores>0)).sum(axis=0)
    assert not changes.any(), changes
    y=np.array(js(ROOT/'key.json'))
    acc=((all_scores[~cal]>0)==y[:,None]).mean(0)
    report=dict(draw=0,methods=METHODS,cached_changes=changes.tolist(),n=len(y),
                accuracy=acc.tolist(),bytes=FILE.stat().st_size,sha=sha(FILE))
    print(report)
    save(OUT/'calibrated.json',report)


def infer(domain,values):
    from capture import extract,load_model
    task=SOURCES[domain]
    texts=[' '.join(s.split()) for s in values]
    if len(texts)!=(1 if task=='sst2' else 2):
        raise ValueError('Supply one review or two questions or sentences.')
    if any(not s or '<|' in s or '|>' in s for s in texts):
        raise ValueError('Supply nonempty text without control tokens.')
    net,tok=load_model('student')
    queries=[prompt(texts,task,'test' if domain=='qqp' else 'transfer',u) for u in (0,1)]
    if max(len(encode(tok,s)) for s in queries)>160:
        raise ValueError('Use shorter text to fit the 160-token prompt limit.')
    h,raw=extract(net,tok,queries)
    with np.load(FILE) as p:
        scores=predict(p,domain,h,raw)[0]
    labels=('negative','positive') if task=='sst2' else ('different meaning','same meaning')
    for name,value in zip(METHODS,scores):
        print(name,labels[int(value>0)])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--export',action='store_true')
    g.add_argument('--source',choices=list(SOURCES))
    p.add_argument('text',nargs='*')
    args=p.parse_args()
    if args.export:
        export()
    else:
        infer(args.source,args.text)
