"""Deterministic matched instructions over labeled English public datasets."""
from pathlib import Path
import json
import hashlib
import re
import random
from collections import Counter
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from preload import REVISIONS

ROOT=Path("results")
SOURCES={
    'glue':('nyu-mll/glue','bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'),
    'paws':('google-research-datasets/paws','161ece9501cf0a11f3e48bd356eaa82de46d6a09'),
    'tweets':('cardiffnlp/tweet_eval','b3a375baf0f409c77e6bc7aa35102b7b3534f8be')
}
# Tuple order is fixed. Use balanced pairs for every task (two prompts per item).
REQUESTS=[
    ('train','glue','sst2','train',256),('train','glue','qqp','train',256),
    ('dev','glue','sst2','train',64),('dev','glue','qqp','train',64),
    ('test','glue','sst2','validation',512),('test','glue','qqp','validation',512),
    ('transfer','paws','labeled_final','test',384),
    ('transfer','tweets','sentiment','test',384),
    ('transfer','glue','mrpc','validation',240)
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,obj):
    with Path(path).open('x') as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False)


def get(domain,folder,part,meta):
    repo,rev=SOURCES[domain]
    path=f'{folder}/{part}-00000-of-00001.parquet'
    source=hf_hub_download(repo,path,revision=rev,repo_type='dataset')
    meta[domain+'/'+path]=dict(repo=repo,revision=rev,digest=sha(source))
    return pq.read_table(source)


def extract(task,row):
    y=row['label']
    if task=='sentiment':
        if y==1:
            return None
        y=int(y==2)
    fields={'sst2':['sentence'],'qqp':['question1','question2'],'labeled_final':['sentence1','sentence2'],
            'mrpc':['sentence1','sentence2'],'sentiment':['text']}[task]
    parts=[' '.join((row[k] or '').split()) for k in fields]
    if y not in (0,1) or any(len(t.split())<5 for t in parts):
        return None
    if any('<|' in t or '|>' in t for t in parts):
        return None
    if len(parts)==2 and parts[0].casefold()==parts[1].casefold():
        return None
    return parts,int(y)


def prompt(parts,task,split,reverse):
    if len(parts)==1:
        target=('positive','negative')[reverse]
        question={'train':f'Is the sentiment {target}?',
                  'dev':f'Is the overall tone {target}?',
                  'test':f'Would you describe the writer’s attitude as {target}?',
                  'transfer':f'Is the sentiment {target}?'}[split]
        context='Text: '+parts[0]
    else:
        context='First: '+parts[0]+'\nSecond: '+parts[1]
        question={
          'train':['Do these questions ask for the same information?',
                   'Do these questions ask for different information?'],
          'dev':['Are these two questions equivalent?', 'Are these two questions different in meaning?'],
          'test':['Would the same answer satisfy both questions because they mean the same thing?',
                  'Do the questions differ in what they are asking?'],
          'transfer':['Do these sentences have the same meaning?',
                      'Do these sentences have different meanings?']}[split][reverse]
    return f"{context}\n{question} Reply with exactly one word, Yes or No."


def encode(tok,user):
    text=tok.apply_chat_template([dict(role='user',content=user)],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)
    return tok.encode(text,add_special_tokens=False)


def main():
    ROOT.mkdir(exist_ok=True)
    name,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    rng=random.Random(73164)
    used=set()
    meta={}
    rows=[]
    for split,domain,task,part,n in REQUESTS:
        table=get(domain,task,part,meta)
        per=Counter()
        idx=list(range(len(table)))
        rng.shuffle(idx)
        for ix in idx:
            data=extract(task,table.slice(ix,1).to_pylist()[0])
            if not data:
                continue
            parts,y=data
            if per[y]>=n//2:
                continue
            keys={re.sub(r'\W','',t.casefold()) for t in parts}
            if '' in keys or used&keys or len(keys)!=len(parts):
                continue
            prompts=[prompt(parts,task,split,k) for k in range(2)]
            tokens=[encode(tok,q) for q in prompts]
            if max(map(len,tokens))>160:
                continue
            used.update(keys)
            uid=hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest()
            rows.append(dict(split=split,task=task,source=part,row=ix,uid=uid,
                             prompts=prompts,ids=tokens,y=[y,1-y]))
            per[y]+=1
            if sum(per.values())==n:
                break
        print(split,task,per,flush=True)
        if sum(per.values())!=n:
            raise ValueError((split,task,n,per))
    for split in ('train','dev','test','transfer'):
        group=[r for r in rows if r['split']==split]
        save(ROOT/(split+'.json'),group)
    save(ROOT/'sources.json',meta)
    save(ROOT/'inputs.json',{p.name:sha(p) for p in ROOT.glob('*.json')})


if __name__=='__main__':
    main()
