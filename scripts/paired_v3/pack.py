"""Bundle outputs after validation, with digests computed on Colab."""
from importlib.metadata import version
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import re
from hashlib import sha256

from items import sha,save
from fit3 import RUN,ROOT
from features import js


def main():
    assert js(RUN/'audit.json')['status']=='passed'
    data = set()
    files = []
    for role in ('student','teacher'):
        for path in (Path(role+'_features.zip'),Path('reserved_'+role+'.zip')):
            with ZipFile(path) as z:
                for name in z.namelist():
                    assert name == Path(name).as_posix()
                    assert sha256(z.read(name)).hexdigest()==sha(name)
                    data.add(Path(name))
            files.append(path)
    assert data==set(ROOT.glob('*.npz')) and len(data)==8
    for name in ['accuracy.csv','comparisons.csv','validation.csv','differences.csv']:
        p=Path(name)
        if not p.is_file():
            p.write_bytes((RUN/name).read_bytes())
        assert sha(p)==sha(RUN/name)
        files.append(p)
    versions={k:version(k) for k in ['numpy','scipy','torch','transformers','huggingface_hub',
                                    'pyarrow','matplotlib','peft']}
    if not (RUN/'runtime.json').exists():
        save(RUN/'runtime.json',dict(python=sys.version,packages=versions))
    extras=[Path('projection.npz'),Path('validation.png')]
    files.extend(extras)
    evidence=[p for p in ROOT.rglob('*') if p.is_file() and p not in data]
    logs=list(Path().glob('*.log'))
    for p in logs:
        assert not re.search(r'(?i)bearer\s+\S+|hf_[a-z0-9]{12,}|token=',p.read_text())
    evidence.extend([*Path().glob('*.py'),*Path().glob('*.md'),*logs,*extras])
    out=Path('evidence.zip')
    with ZipFile(out,'x',compression=ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(evidence):
            z.write(f)
    with ZipFile(out) as z:
        for f in evidence:
            assert sha256(z.read(f.as_posix())).hexdigest()==sha(f)
    files.append(out)
    inventory={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    save('inventory.json',inventory)
    print('Verified',len(evidence),'evidence files and',len(data),'raw records')
    for f in files:
        print(f,f.stat().st_size)


if __name__=='__main__':
    main()
