"""Select once from unused connected components. Keep all incoming labels out of inference."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from transformers import AutoTokenizer

from cohort_study import eligible, candidates
from components import exposures, key
from preload import REVISIONS
from confirmation.common import (CODE, DATA, CACHE, REPORT, GROUPS, FIRST, bind, digest, read, save)

SEED=875219
REQUESTED={"qqp":8192,"paws":1024,"redis":8192}
TRAIN=768


def run():
    assert digest("blind/predictions.json")==FIRST
    assert digest("main_candidates.jsonl")==read("blind/graph.json")["main"]["digest"]
    assert not (DATA/"selection.json").exists()
    prior=read("blind/cases.json")
    banned={r["group"] for r in prior}
    texts=exposures()|{key(r[k]) for r in prior for k in ("a","b")}
    source=defaultdict(set)
    pool=[]
    for row,y in candidates("main"):
        source[row["group"]].add(row["domain"])
        if row["origin"]=="train" and row["group"] not in banned:
            pool.append((row,y))
    model,revision=REVISIONS["student"]
    tok=AutoTokenizer.from_pretrained(model,revision=revision,local_files_only=True,trust_remote_code=False)
    rng=random.Random(SEED)
    rng.shuffle(pool)
    kept=defaultdict(list)
    seen=set()
    skipped=Counter()
    for r,y in pool:
        k,g=r["group"],r["domain"]
        assert y in (0,1)
        if len(kept[g,y])>=REQUESTED[g]+TRAIN:
            continue
        if len(source[k])>1:
            skipped["more_than_one_source"]+=1
        elif k in seen:
            skipped["shared_component"]+=1
        elif not eligible(tok,r):
            skipped["input"]+=1
        else:
            a,b=key(r["a"]),key(r["b"])
            assert a!=b and a not in texts and b not in texts
            seen.add(k)
            texts.update((a,b))
            kept[g,y].append((r,y))
            if len(seen)%4096==0:
                print(len(seen),"accepted",flush=True)
        if len(seen)==sum(2*(TRAIN+n) for n in REQUESTED.values()):
            break
    train,test=[],[]
    counts={}
    for g in GROUPS:
        n=32*((min(len(kept[g,0]),len(kept[g,1]))-TRAIN)//32)
        assert 512<=n<=REQUESTED[g],(g,n)
        counts[g]=n
        for v in (0,1):
            items=kept[g,v]
            rng.shuffle(items)
            train.extend(dict(r,y=y) for r,y in items[:TRAIN])
            test.extend(items[TRAIN:TRAIN+n])
    rng.shuffle(train)
    rng.shuffle(test)
    entries,labels=map(list,zip(*test))
    assert len(train)==4608 and 2*sum(counts.values())==len(entries)
    assert all("y" not in r and "label" not in r for r in entries)
    assert len({r["group"] for r in train+entries})==len(train)+len(entries)
    for root in (DATA,CACHE,REPORT):
        root.mkdir(parents=True,exist_ok=True)
    files=[DATA/"pool_1.json",DATA/"held.json",DATA/"key.json"]
    for f,x in zip(files,(train,entries,labels),strict=True):
        save(f,x)
    meta=dict(seed=SEED,original=FIRST,plan=digest(CODE/"PLAN.md"),script=digest(__file__),
        candidates=digest("main_candidates.jsonl"),requested=REQUESTED,per_class=counts,
        historical_groups=len(banned),training=len(train),held=len(test),
        pools=["pool_1"],files=bind(files),skipped=skipped)
    save(DATA/"selection.json",meta)
    print("Reserved",len(train),len(test),counts,digest(DATA/"selection.json"),flush=True)


if __name__=="__main__":
    run()
