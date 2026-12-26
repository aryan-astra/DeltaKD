"""Prepare new pairs once, excluding texts or components from prior rounds."""
import csv
import json
from pathlib import Path
import random
import re
import unicodedata

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from items import ROOT,encode,prompt,save,sha
from exclude import TARGETS
from preload import REVISIONS

SOURCES={
    'amazon':TARGETS['amazon'],
    'yelp':TARGETS['yelp'],
    'dynasent':('jbeno/sentiment_merged','c99331285986955c4ed0729f3bc80e5b0d00cb06','test_all.csv'),
    'qqp':TARGETS['qqp'],
    'paws':(TARGETS['labeled_final'][0],TARGETS['labeled_final'][1],
            'labeled_final/validation-00000-of-00001.parquet'),
    'redis':('redis/llm-paraphrases','60bf6ea0f579dc32564f2f999aa3c432e9effdf2',
             'data/test-00000-of-00001.parquet')
}
FIELDS={'amazon':['text'],'yelp':['text'],'dynasent':['sentence'],'qqp':['question1','question2'],
        'paws':['sentence1','sentence2'],'redis':['sentence_a','sentence_b']}


def sig(s):
    return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKC',s).casefold())


def components(row):
    return [s.partition(': ')[2] for s in row['prompts'][0].splitlines()[:-1]]


def old_items():
    files=[ROOT/(k+'.json') for k in ('train','dev','test','transfer')]
    files+=[ROOT/'replication'/'external.json']
    return [s for f in files for row in json.loads(f.read_text()) for s in components(row)]


def read_data(task):
    repo,rev,file=SOURCES[task]
    path=Path(hf_hub_download(repo,file,revision=rev,repo_type='dataset'))
    if task=='amazon':
        rows=[json.loads(line) for line in path.read_text().splitlines()]
    elif task=='dynasent':
        rows=[r for r in csv.DictReader(path.open()) if r['source']=='dynasent_r2']
    else:
        t=pq.read_table(path)
        return len(t),lambda i:t.slice(i,1).to_pylist()[0],sha(path)
    return len(rows),lambda i:rows[i],sha(path)


def label(task,r):
    if task=='amazon':
        return None if int(r['label'])==2 else int(int(r['label'])>2)
    if task=='dynasent':
        return {'negative':0,'positive':1}.get(r['label'])
    return int(r['label'])


def main():
    name,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    rng=random.Random(621339)
    used=set(map(sig,old_items()))
    out=[]
    all_y=[]
    provenance={}
    for task in SOURCES:
        n,item,checksum=read_data(task)
        provenance[task]=dict(source=SOURCES[task],digest=checksum)
        order=list(range(n))
        rng.shuffle(order)
        count=[0,0]
        for i in order:
            r=item(i)
            y=label(task,r)
            if y is None or count[y]==160:
                continue
            parts=[' '.join((r[k] or '').split()) for k in FIELDS[task]]
            if any('<|' in p or '|>' in p or len(p.split())<3 for p in parts):
                continue
            keys=set(map(sig,parts))
            if not all(keys) or len(keys)<len(parts) or used&keys:
                continue
            q=[prompt(parts,task,('test' if task=='qqp' else 'transfer'),u) for u in (0,1)]
            if max(len(encode(tok,s)) for s in q)>160:
                continue
            used.update(keys)
            out.append(dict(task=task,row=i,prompts=q))
            all_y.append(y)
            count[y]+=1
            if count==[160,160]:
                break
        print(task,count,flush=True)
        assert count==[160,160]
    save(ROOT/'holdout.json',out)
    save(ROOT/'gold.json',all_y)
    save(ROOT/'manifest.json',dict(provenance=provenance,n=len(out),
         inputs=sha(ROOT/'holdout.json'),key=sha(ROOT/'gold.json')))


if __name__=='__main__':
    main()
