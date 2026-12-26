"""New confirmation sample with calibration-only rows separate from scored rows."""
import csv
import random
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from items import ROOT,save,sha,prompt,encode
from fresh import SOURCES,FIELDS,sig,components,old_items,read_data,label
from features import OUT,js
from preload import REVISIONS


def sample(task):
    if task!='dynasent':
        return read_data(task)
    repo,rev,name=SOURCES[task]
    path=hf_hub_download(repo,name,revision=rev,repo_type='dataset')
    with open(path) as f:
        r=[a for a in csv.DictReader(f) if a['source']=='dynasent_r1']
    return len(r),lambda i:r[i],sha(path)


def main():
    name,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    rng=random.Random(198342)
    used=set(map(sig,old_items()))
    for row in js(ROOT/'holdout.json'):
        used.update(map(sig,components(row)))
    rows=[]
    answers=[]
    for task in SOURCES:
        n,item,checksum=sample(task)
        assert checksum==js(ROOT/'manifest.json')['provenance'][task]['digest']
        indices=list(range(n))
        rng.shuffle(indices)
        count=[0,0]
        cal=0
        for i in indices:
            r=item(i)
            y=label(task,r)
            if y is None or (cal>=128 and count[y]>=160):
                continue
            parts=[' '.join((r[f] or '').split()) for f in FIELDS[task]]
            if any('<|' in t or '|>' in t or len(t.split())<3 for t in parts):
                continue
            keys=set(map(sig,parts))
            if not all(keys) or len(keys)<len(parts) or used&keys:
                continue
            q=[prompt(parts,task,'test' if task=='qqp' else 'transfer',u) for u in (0,1)]
            if max(len(encode(tok,p)) for p in q)>160:
                continue
            used.update(keys)
            calibration=cal<128
            if calibration:
                cal+=1
            else:
                count[y]+=1
                answers.append(y)
            rows.append(dict(task=task,row=i,prompts=q,calibration=calibration))
            if sum(count)==320:
                break
        print(task,cal,count,flush=True)
        assert count==[160,160] and cal==128
    save(ROOT/'confirm.json',rows)
    save(ROOT/'key.json',answers)
    save(OUT/'confirm_lock.json',{str(k):sha(k) for k in ['CONFIRM.md','confirmation.py',
         ROOT/'confirm.json',ROOT/'key.json',OUT/'lock.json',OUT/'sst2_fits.npz',OUT/'qqp_fits.npz']})


if __name__=='__main__':
    main()
