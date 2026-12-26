"""Generate the reserved test after protocol selection, with no new adaptation."""
from transformers import AutoTokenizer
from cohort import draw, DOMAINS
from features import js, ROOT
from fresh import sig, old_items, components
from preload import REVISIONS
from items import sha, save
from fit3 import RUN


def main():
    name, rev = REVISIONS['student']
    tok = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
    used = set(map(sig, old_items()))
    for split in ('holdout', 'prior', 'adapt', 'blind'):
        for row in js(ROOT/(split+'.json')):
            used.update(map(sig, components(row)))
    for n in (1024, 800, 640):
        new = draw(DOMAINS, 971523, n, used.copy(), tok)
        if new is not None:
            break
    if new is None:
        raise ValueError('Insufficient unused examples')
    rows, answers = new
    selected = [r for r in rows if not r['calibration']]
    keys = [sig(s) for r in selected for s in components(r)]
    assert len(keys) == 2*len(selected) == len(set(keys)) and not set(keys) & used
    assert len(selected) == len(answers) == 3*n
    save(ROOT/'reserved.json', selected)
    save(ROOT/'reserved_key.json', answers)
    paths = ['VALIDATION.md','reserve.py',RUN/'heads.npz',RUN/'locked.json',
             ROOT/'reserved.json', ROOT/'reserved_key.json']
    save(RUN/'reserve_lock.json', {str(k):sha(k) for k in paths})
    print('Reserved', n, 'per source', sha(RUN/'reserve_lock.json'))


if __name__ == '__main__':
    main()
