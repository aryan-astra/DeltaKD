"""Archive private research outputs and verify all archives inside Colab."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from importlib.metadata import version
from hashlib import sha256
import sys
import re

from features import ROOT,OUT,js
from items import sha,save


def add_archive(name,files):
    path=Path(name+'.zip')
    if not path.exists():
        with ZipFile(path,'x',compression=ZIP_DEFLATED,compresslevel=1) as z:
            for file in sorted(files):
                z.write(file)
    with ZipFile(path) as z:
        assert sorted(z.namelist())==sorted(p.as_posix() for p in files)
        for p in files:
            assert sha256(z.read(p.as_posix())).hexdigest()==sha(p)
    return path


def main():
    assert js(OUT/'audit.json')['status']=='passed'
    files=[]
    raw=set()
    for key in ['train','dev','holdout','confirm']:
        pair=[ROOT/(key+'_'+role+'.npz') for role in ('student','teacher')]
        if key in ['train','dev']:
            files.append(add_archive(key,pair))
        else:
            for p in pair:
                files.append(add_archive(p.stem,[p]))
        raw.update(pair)
    for src,dest in [('confirm_results.csv','accuracy.csv'),('confirm_deltas.csv','comparisons.csv')]:
        p=Path(dest)
        if not p.exists():
            p.write_bytes((OUT/src).read_bytes())
        assert sha(p)==sha(OUT/src)
        files.append(p)
    other=[Path(k) for k in ['results.png','student.npz','calibrated.npz']]
    files.extend(other)
    logs=list(Path().glob('*.log'))
    for p in logs:
        assert re.search(r'(?i)bearer\s+\S+|hf_[a-z0-9]{12,}|token=',p.read_text()) is None
    versions={k:version(k) for k in ('torch','numpy','scipy','transformers','pyarrow',
                                         'huggingface_hub','matplotlib')}
    save(OUT/'runtime.json',dict(python=sys.version,packages=versions))
    evidence=[p for p in ROOT.rglob('*') if p.is_file() and p not in raw]
    evidence.extend([*Path().glob('*.py'),*Path().glob('*.md'),*logs,*other])
    files.append(add_archive('evidence',evidence))
    index={f.name:dict(sha256=sha(f),bytes=f.stat().st_size) for f in files}
    print('Checked',len(evidence),'files plus',len(raw),'activation files')
    for k,v in index.items():
        print(k,v['bytes'])
    save('inventory.json',index)


if __name__=='__main__':
    main()
