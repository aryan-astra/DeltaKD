"""Bundle private data, weights and reproducibility records separately."""
import json
import sys
import zipfile
from pathlib import Path
import hashlib

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def package(name,files):
    archive=Path(name+'.zip')
    sums=[]
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in sorted(files):
            sums.append(digest(f)+'  '+str(f))
            z.write(f)
        z.writestr(name+'_checksums.txt','\n'.join(sums)+'\n')
    with zipfile.ZipFile(archive) as z:
        assert not z.testzip()
    print(archive,len(files),archive.stat().st_size,digest(archive),flush=True)


def main():
    base=Path('results')
    sources={p for p in base.iterdir() if p.is_file() and p.suffix in ('.json','.npz')}
    models={p for label in ('fits','pilot') for p in (base/label).rglob('*') if p.is_file()}
    if sys.argv[1]=='models':
        assert len(list((base/'fits').glob('*/fit.json')))==24
        package('adapters',models)
        package('reference',sources)
    else:
        remaining={p for p in base.rglob('*') if p.is_file()}-sources-models
        remaining.update(p for p in Path('.').iterdir() if p.suffix in ('.py','.md','.log'))
        package('evidence',remaining)
        all_files=set()
        inventory={}
        for a in ['adapters.zip','reference.zip','evidence.zip']:
            archive=Path(a)
            with zipfile.ZipFile(archive) as z:
                for row in z.read(archive.stem+'_checksums.txt').decode().splitlines():
                    sha,name=row.split('  ',1)
                    assert hashlib.sha256(z.read(name)).hexdigest()==sha==digest(Path(name))
                    all_files.add(Path(name))
            inventory[a]=dict(bytes=archive.stat().st_size,sha256=digest(archive))
        assert all_files==sources|models|remaining
        with open('inventory.json','x') as f:
            json.dump(dict(archives=inventory,files=len(all_files)),f)
        print('Verified',len(all_files))


if __name__=='__main__':
    main()
