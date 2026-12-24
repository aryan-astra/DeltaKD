"""Single-presentation inference on new four-choice science questions in a GPU runtime."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from capture import collect
from data import ROOT, digest, save
from learn import features
from signals import adjust


def predict(source, name):
    if not re.fullmatch(r'demo_[a-z0-9_]+', name):
        raise ValueError('Use a new demo_ name')
    dest = ROOT/(name+'.json')
    rows = json.loads(source.read_text())
    if not rows or any(set(r) != {'question','options'} or not isinstance(r['question'],str)
                       or not r['question'].strip() or not isinstance(r['options'],list)
                       or len(r['options']) != 4 or
                       not all(isinstance(s,str) and s and s==s.strip() for s in r['options'])
                       for r in rows):
        raise ValueError('Supply a list of questions, each with four nonempty answer texts')
    lock = json.loads((ROOT/'lock.json').read_text())
    if digest(ROOT/'model.npz') != lock['files']['model.npz']:
        raise ValueError('Unexpected head weights')
    save(dest, rows)
    collect('student',[name],1)
    x,_ = features(name)
    with np.load(ROOT/'model.npz') as m:
        w = m['w'][:,list(m['names']).index('aligned')]
        scores = ((adjust(x,m['b'])/m['sd'])@w)[:,0]
    results=[dict(choice='ABCD'[j], answer=r['options'][j], scores=s.tolist())
             for j,r,s in zip(scores.argmax(1),rows,scores,strict=True)]
    save(ROOT/(name+'_answers.json'),results)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('--name',default='demo_first')
    args=parser.parse_args()
    predict(args.input,args.name)
