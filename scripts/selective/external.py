"""Freeze and collect new student inputs for one final replication."""
import hashlib
import random
import re
from unittest.mock import patch
import json
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
import frozen
from items import ROOT, SOURCES, save, sha, encode, prompt
from preload import REVISIONS

EXT=ROOT/'replication'
TARGETS={
    'amazon':('mteb/amazon_reviews_multi','c379a6705fec24a2493fa68e011692605f44e119','en/test.jsonl'),
    'yelp':('fancyzhx/yelp_polarity','bbf1c97a1f0cf005e5aded43839fd814654a1557',
            'plain_text/test-00000-of-00001.parquet'),
    'qqp':(*SOURCES['glue'],'qqp/validation-00000-of-00001.parquet'),
    'labeled_final':(*SOURCES['paws'],'labeled_final/test-00000-of-00001.parquet')
}


def norm(q):
    return re.sub(r'\W','',q.casefold())


def prepare(tok):
    EXT.mkdir(exist_ok=True)
    prng=random.Random(34719)
    used=set()
    for part in ('train','dev','test','transfer'):
        for row in frozen.rows(part):
            for text in row['prompts'][0].splitlines()[:-1]:
                used.add(norm(text.partition(': ')[2]))
    records=[]
    provenance={}
    for key,(repo,rev,filename) in TARGETS.items():
        path=hf_hub_download(repo,filename,repo_type='dataset',revision=rev)
        provenance[key]=dict(repo=repo,rev=rev,filename=filename,checksum=sha(path))
        if key=='amazon':
            table=[json.loads(line) for line in open(path)]
        else:
            table=pq.read_table(path)
        count=[0,0]
        calib=0
        order=list(range(len(table)))
        prng.shuffle(order)
        for i in order:
            r=table[i] if key=='amazon' else table.slice(i,1).to_pylist()[0]
            y=int(r['label'])
            if key=='amazon':
                if y==2:
                    continue
                y=int(y>2)
            assert y in (0,1)
            if calib>=128 and count[y]>=384:
                continue
            fields={'amazon':['text'],'yelp':['text'],'qqp':['question1','question2'],
                    'labeled_final':['sentence1','sentence2']}[key]
            strings=[' '.join((r[f] or '').split()) for f in fields]
            sig={norm(s) for s in strings}
            if not all(5<=len(s.split()) and '<|' not in s and '|>' not in s for s in strings):
                continue
            if len(sig)!=len(strings) or sig&used or '' in sig:
                continue
            mode='test' if key=='qqp' else 'transfer'
            pair=[prompt(strings,key,mode,u) for u in range(2)]
            ids=[encode(tok,s) for s in pair]
            if max(map(len,ids))>160:
                continue
            used.update(sig)
            role='calibration' if calib<128 else 'scored'
            if role=='calibration':
                calib+=1
            else:
                count[y]+=1
            records.append(dict(task=key,role=role,row=i,prompts=pair,ids=ids,
                           uid=hashlib.sha256(json.dumps(sorted(sig)).encode()).hexdigest(),
                           y=[y,1-y] if role=='scored' else None))
            if sum(count)==768:
                break
        print(key,count,calib,flush=True)
        assert count==[384,384] and calib==128
    save(EXT/'external.json',records)
    save(EXT/'inputs.json',dict({'external.json':sha(EXT/'external.json')},sources=provenance,
         lock=sha(ROOT/'lock.json'),plan=sha('EXTERNAL.md'),script=sha('external.py'),
         weights={t:sha(ROOT/'analysis'/(t+'_heads.npz')) for t in ['sst2','qqp']}))


def main():
    model_id,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev,local_files_only=True)
    prepare(tok)
    net=frozen.model('student')
    with patch.object(frozen,'ROOT',EXT):
        frozen.collect(net,tok,'student','external')


if __name__=='__main__':
    main()
