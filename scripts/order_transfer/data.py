"""Prepare four-answer science questions from fixed public releases on Colab."""
import hashlib
import json
import re
import random
from pathlib import Path

ARC = '210d026faf9955653af8916fad021475a3f00453'
OBQA = '388097ea7776314e93a529163e0fea805b8a6454'
SCIQ = '2c94ad3e1aafab77146f384e23536f97a4849815'
ROOT = Path("artifacts/signal")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)


def prepare():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    ROOT.mkdir(exist_ok=True, parents=True)
    seen = set()
    record = {}
    for split in ('train', 'validation', 'test'):
        data = []
        for name, repo, rev, folder in [
            ('easy', 'ai2_arc', ARC, 'ARC-Easy'),
            ('hard', 'ai2_arc', ARC, 'ARC-Challenge'),
            ('book', 'openbookqa', OBQA, 'main'),
            ('sciq', 'sciq', SCIQ, 'data'),
        ]:
            if split != 'test' and repo != 'ai2_arc':
                continue
            fn = f'{folder}/{split}-00000-of-00001.parquet'
            raw = Path(hf_hub_download('allenai/'+repo, filename=fn, revision=rev,
                                       repo_type='dataset'))
            rows = pq.read_table(raw).to_pylist()
            start = len(data)
            for r in rows:
                question = r.get('question', r.get('question_stem')).strip()
                key = re.sub(r'[^a-z0-9]', '', question.lower())
                if name == 'sciq':
                    opts = [r['correct_answer']] + [r[f'distractor{i}'] for i in (1,2,3)]
                    idx = 0
                else:
                    opts = r['choices']['text']
                    idx = r['choices']['label'].index(r['answerKey'])
                if len(opts) != 4 or key in seen:
                    continue
                opts = [o.strip() for o in opts]
                if not all(opts) or len({o.casefold() for o in opts}) != 4:
                    continue
                seen.add(key)
                rid = hashlib.sha256(key.encode()).hexdigest()
                perm = list(range(4))
                random.Random('delta1/'+rid).shuffle(perm)
                data.append(dict(uid=rid, task=name, question=question,
                                 options=[opts[k] for k in perm], label=perm.index(idx)))
            record[name+'/'+split] = dict(raw=len(rows), used=len(data)-start, sha256=digest(raw))
            print(name, split, record[name+'/'+split], flush=True)
        save(ROOT/(split+'.json'), data)
    save(ROOT/'sources.json', record)


if __name__ == '__main__':
    prepare()
