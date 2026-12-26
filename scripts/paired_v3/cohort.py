"""Recover the old exclusion list and draw a fresh paraphrase sample."""
import random
from transformers import AutoTokenizer

from confirmation import sample
from fresh import FIELDS, SOURCES, components, label, old_items, sig
from features import ROOT, js
from items import encode, prompt, save, sha
from preload import REVISIONS

DOMAINS = ('qqp', 'paws', 'redis')
COUNTS = (640, 480, 320, 240, 160)
REFERENCE = '2066f5e5fef8ddd962521856037401721227965f14705ce5f1a51996d3b31457'


def draw(domains, seed, n, used, tok):
    rng = random.Random(seed)
    rows, answers = [], []
    for task in domains:
        size, get, digest = sample(task)
        assert digest == js(ROOT/'manifest.json')['provenance'][task]['digest']
        indices = list(range(size))
        rng.shuffle(indices)
        count = [0, 0]
        cal = 0
        for i in indices:
            r = get(i)
            y = label(task, r)
            if y is None or (cal >= 128 and count[y] >= n//2):
                continue
            parts = [' '.join((r[f] or '').split()) for f in FIELDS[task]]
            if any('<|' in v or '|>' in v or len(v.split()) < 3 for v in parts):
                continue
            keys = set(map(sig, parts))
            if not all(keys) or len(keys) < len(parts) or used & keys:
                continue
            split = 'test' if task == 'qqp' else 'transfer'
            q = [prompt(parts, task, split, k) for k in (0, 1)]
            if max(len(encode(tok, v)) for v in q) > 160:
                continue
            used.update(keys)
            calibration = cal < 128
            if calibration:
                cal += 1
            else:
                count[y] += 1
                answers.append(y)
            rows.append(dict(task=task, row=i, prompts=q, calibration=calibration))
            if sum(count) == n:
                break
        print(task, size, cal, count, flush=True)
        if cal != 128 or count != [n//2]*2:
            return None
    return rows, answers


def main():
    name, revision = REVISIONS['student']
    tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    used = set(map(sig, old_items()))
    for row in js(ROOT/'holdout.json'):
        used.update(map(sig, components(row)))
    old, _ = draw(SOURCES, 198342, 320, used, tok)
    save(ROOT/'prior.json', old)
    assert sha(ROOT/'prior.json') == REFERENCE
    for n in COUNTS:
        new = draw(DOMAINS, 391527, n, used.copy(), tok)
        if new is not None:
            break
    if new is None:
        raise ValueError('Insufficient eligible pairs')
    rows, answers = new
    keys = [sig(t) for r in rows for t in components(r)]
    assert len(keys) == 2*len(rows) == len(set(keys)) and not set(keys) & used
    train = [r for r in js(ROOT/'train.json') if r['task'] == 'qqp']
    assert len(train) == 256
    save(ROOT/'source.json', train)
    for k, flag in [('adapt', True), ('blind', False)]:
        save(ROOT/(k+'.json'), [r for r in rows if r['calibration'] == flag])
    save(ROOT/'answers.json', answers)
    save(ROOT/'cohort.json', dict(per_source=n, components=len(keys),
         files={k:sha(ROOT/(k+'.json')) for k in ['answers','source','blind','adapt','prior']}))


if __name__ == '__main__':
    main()
