"""New out-of-domain check. Reuse all ARC features and change only the instruction."""
import hashlib
import json
import random
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
import capture
from data import save, ROOT, digest

REVISION='218ec52e09a7e7462a5400043bb9a69a41d06b76'


def render(tok, row, r):
    text='Select the most plausible continuation. Reply with only the letter A, B, C, or D.\n'
    text+=row['question']+'\n'
    anchors=[]
    for i,c in enumerate('ABCD'):
        start=len(text)
        text+=c+'. '+row['options'][(i+r)%4]
        anchors.append((start,start+3,len(text)-1))
        text+='\n'
    chat=tok.apply_chat_template([dict(role='user',content=text.rstrip())],
                                 tokenize=False,add_generation_prompt=True,enable_thinking=False)
    base=chat.index(text.rstrip())
    tokens=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
    lookup={x-base:j for j,(a,b) in enumerate(tokens.offset_mapping) for x in range(a,b)}
    return tokens.input_ids,[[lookup[k] for k in group] for group in anchors]


def main():
    f=Path(hf_hub_download('Rowan/hellaswag','data/validation-00000-of-00001.parquet',
                           repo_type='dataset',revision=REVISION))
    data=pq.read_table(f).to_pylist()
    # One example per source video to reduce within-source dependence.
    random.Random(11827).shuffle(data)
    seen=set()
    prompts=[]
    for r in data:
        if r['source_id'] in seen:
            continue
        seen.add(r['source_id'])
        q=r['ctx'].strip()
        opts=[t.strip() for t in r['endings']]
        if len(set(opts))!=4 or not all(opts):
            continue
        uid=hashlib.sha256(q.encode()).hexdigest()
        seq=list(range(4))
        random.Random('delta1/'+uid).shuffle(seq)
        prompts.append(dict(uid=uid,task='story',question=q,options=[opts[i] for i in seq],
                            label=seq.index(int(r['label']))))
        if len(prompts)==1536:
            break
    print('Examples',len(prompts), 'sources',len(seen))
    save(ROOT/'story.json',prompts)
    save(ROOT/'story_plan.json',dict(source=digest(f),inputs=digest(ROOT/'story.json'),
        seed=11827,revision=REVISION,original=digest(ROOT/'lock.json'),
        plan='Check 512-example self scores against matched labeled, teacher-feature and bias-only '
             'controls. Equal grid, five fixed subsets, select using ARC validation. Score single '
             'presentations averaged over rotations and report correctness on all four. '
             'Also test the centered letter margin as an unpenalized prior in all three methods. '
             'Do not select settings or change methods from story results.'))
    with patch.object(capture,'encode',render):
        capture.collect('student',['story'],4)


if __name__=='__main__':
    main()
