"""Predeclared follow-up using new MMLU test questions and fixed science readouts."""
import hashlib
import json
import random
import re

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from data import ROOT, save, digest

REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
SUBJECTS = ('astronomy','conceptual_physics','college_physics','high_school_physics',
            'college_chemistry','high_school_chemistry','electrical_engineering',
            'high_school_geography','high_school_statistics','college_mathematics')


def main():
    path=hf_hub_download('cais/mmlu',repo_type='dataset',revision=REVISION,
                         filename='all/test-00000-of-00001.parquet')
    rows=pq.read_table(path).to_pylist()
    used={r['uid'] for k in ('train','validation','test')
          for r in json.loads((ROOT/(k+'.json')).read_text())}
    result=[]
    for r in rows:
        if r['subject'] not in SUBJECTS:
            continue
        question=r['question'].strip()
        key=re.sub(r'[^a-z0-9]', '', question.lower())
        uid=hashlib.sha256(key.encode()).hexdigest()
        answers=[a.strip() for a in r['choices']]
        if uid in used or not all(answers) or len({x.casefold() for x in answers})!=4:
            continue
        used.add(uid)
        perm=list(range(4))
        random.Random('delta1/'+uid).shuffle(perm)
        result.append(dict(task=r['subject'],uid=uid,question=question,
                           options=[answers[i] for i in perm],label=perm.index(r['answer'])))
    for s in SUBJECTS:
        print(s,sum(p['task']==s for p in result))
    save(ROOT/'replica.json',result)
    save(ROOT/'replica_lock.json',dict(original=digest(ROOT/'lock.json'),
        stopping=digest(ROOT/'stopping.json'),replica=digest(ROOT/'replica.json'),
        revision=REVISION,subjects=SUBJECTS,
        plan="Fixed aligned vs fixed labels and self scores, centered, low labels and adaptive replay. "
        "Primary check: beat centered on all-four pass rate and within one point of labels on average "
        "accuracy (paired 95% lower bounds). Check one/two/four-pass early stopping against four calls at "
        "the original 2 percent development disagreement budget. Require less than 2.5 mean calls "
        "and lower accuracy difference bound above -1 point. Report every method."))


if __name__=='__main__':
    main()
