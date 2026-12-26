"""Cache the same complementary teacher calls for all training conditions."""
import json
import time
import numpy as np
import torch
from fetch import ROOT
from items import save,sha
from sample import queries
from capture import load_model,extract


def main():
    net,tok=load_model('teacher')
    for split in ('train','dev','test'):
        p=ROOT/f'{split}.json'
        rows=json.loads(p.read_text())
        path=ROOT/f'{split}_teacher.npz'
        if path.exists():
            assert sha(path)==json.loads(path.with_suffix('.json').read_text())['digest']
            continue
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        prompts=[s for r in rows for s in queries(r['domain'],[r['a'],r['b']])]
        h,logits=extract(net,tok,prompts)
        data={'logits':logits}
        if split=='train':
            data['h']=h
        np.savez(path,**data)
        meta=dict(rows=len(rows),seconds=time.monotonic()-start,digest=sha(path),
                  source=sha(p),peak_mib=torch.cuda.max_memory_allocated()/2**20)
        save(path.with_suffix('.json'),meta)
        print(split,meta,flush=True)
        del data,h,logits


if __name__=='__main__':
    main()
