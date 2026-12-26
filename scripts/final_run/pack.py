"""Verify all file contents in Colab and separate public inference code from private records."""
from pathlib import Path
from importlib.metadata import version
import sys
import re
import shutil
from archive import raw,archive
from fetch import ROOT
from prefix import read
from items import save,sha


def main():
    assert read(ROOT/'audit.json')['status']=='passed'
    assert sha('readouts.npz')==read(ROOT/'readouts.json')['digest']
    assert sha('student.safetensors')==read(ROOT/'locked.json')['student.safetensors']
    version_path=Path('runtime.json')
    if not version_path.exists():
        versions={k:version(k) for k in ('torch','numpy','scipy','transformers','huggingface_hub',
            'pyarrow','scikit-learn','matplotlib','safetensors','peft')}
        save(version_path,dict(python=sys.version,packages=versions))
    student=[Path(k) for k in ('INFERENCE.md','student.safetensors','readouts.npz','runtime.json',
             'adapter.py','items.py','preload.py','capture.py','fetch.py','sample.py','prefix.py',
             'demo.py','readouts.py')]
    files=[archive('DeltaKD_student',student)]
    packed=set()
    for name,parts in raw().items():
        files.append(archive(name,parts))
        packed.update(parts)
    logs=list(Path().glob('*.log'))
    for p in logs:
        assert not re.search(r'(?i)bearer\s+\S+|hf_[a-z0-9]{12,}|token=',p.read_text())
    contents=[p for p in ROOT.rglob('*') if p.is_file() and p not in packed]
    contents.extend(list(Path().glob('*.py'))+list(Path().glob('*.md'))+logs)
    extra=[version_path,Path('projection.npz'),Path('student.safetensors'),Path('readouts.npz'),
           Path('comparison.png')]
    contents.extend(extra)
    files.append(archive('evidence',contents))
    files.append(Path('comparison.png'))
    for name in ('classification.csv','contrasts.csv','verdict.json','audit.json'):
        shutil.copyfile(ROOT/name,name)
        files.append(Path(name))
    inventory={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    save('inventory.json',inventory)
    print('Evidence entries',len(contents),'plus',len(packed),'feature files')
    for f in files:
        print(f, f.stat().st_size)


if __name__=='__main__':
    main()
