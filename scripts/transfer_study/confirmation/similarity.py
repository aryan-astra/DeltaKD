"""Exact word-bigram Jaccard threshold search using a short rare-token prefix."""
from collections import Counter,defaultdict
import re
import unicodedata

import numpy as np
import pandas as pd

from confirmation.common import DATA,CODE,CACHE,digest,read,save,check_key,bind


def phrases(t):
    words=re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",t).casefold())
    return frozenset(zip(words,words[1:]))


class Match:
    def __init__(self,rows):
        self.grams=[]
        self.loc=[]
        self.index=defaultdict(list)
        for ref,side in rows:
            q=phrases(side)
            if not q:
                continue
            i=len(self.grams)
            self.grams.append(q)
            self.loc.append(ref)
            for gram in q:
                self.index[gram].append(i)

    def find(self,text):
        q=phrases(text)
        if not q:
            return None
        # J >= 4/5 needs at least ceil(4 |q|/5) shared elements.
        # Any prefix one longer than the maximum number of mismatches must overlap.
        prefix=len(q)-(4*len(q)+4)//5+1
        order=sorted(q,key=lambda k:(len(self.index.get(k,())),k))
        pool=set()
        for gram in order[:prefix]:
            pool.update(self.index.get(gram,()))
        for i in sorted(pool):
            p=self.grams[i]
            if 4*len(q)>5*len(p) or 4*len(p)>5*len(q):
                continue
            common=len(p&q)
            union=len(q)+len(p)-common
            if 5*common>=4*union:
                return self.loc[i],common,union
        return None


def test():
    rng=np.random.default_rng(91013)
    def make():
        return " ".join(rng.choice(list("abcde"),size=rng.integers(2,14)))
    t=Match([(j,make()) for j in range(900)])
    for _ in range(300):
        row=make()
        q=phrases(row)
        other=any(5*len(q&p)>=4*len(q|p) for p in t.grams)
        assert (t.find(row) is not None)==other
    a=Match([(0,"the brown cat sat down")])
    assert a.find("The brown cat sat down today")[1:]==(4,5)
    assert a.find("The brown cat sat down here today") is None


def run():
    test()
    check_key()
    files=["run/train.json","run/dev.json","run/test.json","blind/cases.json",DATA/"pool_1.json"]
    def references():
        for source in files:
            for i,row in enumerate(read(source)):
                for side in ("a","b"):
                    yield (str(source),i,side),row[side]
    engine=Match(references())
    query=read(DATA/"held.json")
    bits=np.zeros(len(query),bool)
    hits=[]
    count=Counter()
    for i,row in enumerate(query):
        assert "y" not in row
        for side in ("a","b"):
            found=engine.find(row[side])
            if found:
                (file,idx,ref),over,union=found
                bits[i]=True
                hits.append(dict(query=i,side=side,source=row["domain"],reference=file,
                                 reference_row=idx,reference_side=ref,shared=over,union=union))
        if bits[i]:
            count[row["domain"]]+=1
    np.savez(CACHE/"sensitivity.npz",flag=bits)
    pd.DataFrame(hits,columns=["query","side","source","reference","reference_row","reference_side",
                              "shared","union"]).to_csv(CACHE/"witnesses.csv",index=False)
    files.extend([DATA/"held.json",CODE/"SIMILARITY.md",CODE/"similarity.py",
                  CACHE/"sensitivity.npz",CACHE/"witnesses.csv"])
    save(CACHE/"sensitivity_check.meta",dict(checked=len(query),matched=int(bits.sum()),
          sides=len(engine.grams),groups=dict(count),files=bind(files)))
    print("Prior sides",len(engine.grams),"matches",int(bits.sum()),dict(count),"witnesses",len(hits))


if __name__=="__main__":
    run()
