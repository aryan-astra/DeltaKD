"""Make component-disjoint inputs and separate evaluation keys before fitting."""
import csv
import json
import random
import re
import unicodedata
import zipfile

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from fetch import ROOT,HISTORY,ARCHIVE,fetch
from items import save,sha,encode,prompt
from preload import REVISIONS

MAIN=('qqp','paws','redis')
FIELDS={'qqp':('question1','question2'),'paws':('sentence1','sentence2'),
        'redis':('sentence_a','sentence_b'),'parade':('Definition1','Definition2')}


def sig(t):
    return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKC',t).casefold())


def history():
    assert sha(HISTORY)==ARCHIVE
    seen=set()
    with zipfile.ZipFile(HISTORY) as f:
        for name in ('train','dev','test','transfer','replication/external',
                     'holdout','prior','adapt','blind','reserved'):
            for row in json.loads(f.read('results/'+name+'.json')):
                parts=row['prompts'][0].splitlines()[:-1]
                seen.update(sig(s.partition(': ')[2]) for s in parts)
    return seen


def queries(g,parts):
    split='test' if g=='qqp' else 'transfer'
    return [prompt(parts,g,split,k) for k in (0,1)]


def main():
    name,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    files=json.loads((ROOT/'sources.json').read_text())['files']
    rng=random.Random(591029)
    seen=history()
    initial=len(seen)
    data={s:[] for s in ['test','dev','train']}
    answers=[]
    def sample(g,split,n):
        source='test' if split=='test' else 'train'
        path=fetch(g,source)
        assert sha(path)==files[g+'/'+source]['digest']
        external=g=='parade'
        if external:
            with path.open() as f:
                tab=list(csv.DictReader(f,delimiter='\t'))
            assert len(tab)==1357
            order=range(len(tab))
        else:
            tab=pq.read_table(path)
            order=rng.sample(range(len(tab)),min(len(tab),160000))
        count=[0,0]
        for i in order:
            r=tab[i] if external else tab.slice(i,1).to_pylist()[0]
            y=int(r['Binary labels' if external else 'label'])
            assert y in [0,1]
            if not external and count[y]>=n//2:
                continue
            a,b=[' '.join((r[k] or '').split()) for k in FIELDS[g]]
            if any('<|' in s or '|>' in s or len(s.split())<(1 if external else 3) for s in (a,b)):
                continue
            keys={sig(a),sig(b)}
            if '' in keys or len(keys)<2 or seen&keys:
                continue
            q=queries(g,[a,b])
            if max(len(encode(tok,v)) for v in q)>160:
                continue
            if split=='train' and len(encode(tok,queries(g,[b,a])[0]))>160:
                continue
            if not external:
                seen.update(keys)
            row=dict(domain=g,idx=i,a=a,b=b)
            if external:
                row['entity']=r['Entity']
            if split=='test':
                answers.append(y)
            else:
                row['y']=y
            data[split].append(row)
            count[y]+=1
            if not external and sum(count)==n:
                break
        print(split,g,count,flush=True)
        assert external or count==[n//2]*2
        if external:
            for r in data[split]:
                if r['domain']==g:
                    seen.update([sig(r['a']),sig(r['b'])])
    for group in MAIN:
        sample(group,'test',800)
    sample('parade','test',None)
    for group in MAIN:
        sample(group,'dev',256)
        sample(group,'train',1536)
    for split,rows in data.items():
        save(ROOT/(split+'.json'),rows)
    save(ROOT/'key.json',answers)
    print('History',initial,'components, total',len(seen))
    save(ROOT/'manifest.json',{str(p):sha(p) for p in ROOT.glob('*.json')})


if __name__=='__main__':
    main()
