"""Exploratory follow-up on the already locked decisions. No refitting or new predictions."""
import csv
import numpy as np
from grade import intervals
from fetch import ROOT
from prefix import read
from sample import MAIN
from items import sha


def main():
    assert all(sha(k)==v for k,v in read(ROOT/'locked.json').items())
    with (ROOT/'decisions.csv').open() as f:
        rows=list(csv.DictReader(f))
    targets=np.array([int(r['gold']) for r in rows])
    group=np.array([r['domain'] for r in rows])
    ent=np.array([r.get('entity','') for r in read(ROOT/'test.json')])
    controls=['teacher','previous','features','frozen_scores']
    def hit(k):
        return (np.array([int(r[k]) for r in rows])==targets).astype('d')
    delta=np.column_stack([hit('frozen_labels')-hit(c) for c in controls])
    with open('exploratory.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['group','model','control','difference','low','high','wins','losses'])
        for g in ['core',*MAIN,'parade']:
            m=np.isin(group,MAIN) if g=='core' else group==g
            lo,hi=intervals(delta[m],group[m],targets[m],ent[m])
            for j,c in enumerate(controls):
                d=delta[m,j]
                w.writerow([g,'frozen_labels',c,d.mean(),lo[j],hi[j],(d>0).sum(),(d<0).sum()])
                if g=='core' or c=='teacher':
                    print(g,c,np.round(np.array([d.mean(),lo[j],hi[j]])*100,3),flush=True)


if __name__=='__main__':
    main()
