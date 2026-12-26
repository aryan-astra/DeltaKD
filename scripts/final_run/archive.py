"""Preserve raw teacher states and student readouts. Prefix caches can be regenerated."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

from items import save,sha
from fetch import ROOT


def archive(name,files):
    dest=Path(name+'.zip')
    if not dest.exists():
        with ZipFile(dest,'x',compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(files):
                z.write(p)
    with ZipFile(dest) as z:
        assert sorted(z.namelist())==sorted(p.as_posix() for p in files)
        for p in files:
            assert sha256(z.read(p.as_posix())).hexdigest()==sha(p)
    print(dest,dest.stat().st_size,sha(dest),flush=True)
    return dest


def raw():
    return {'teacher_states':[ROOT/f'{s}_teacher.npz' for s in ('train','dev','test')],
            'student_fit':[ROOT/f'{s}_student.npz' for s in ('train','reverse')],
            'student_eval':[ROOT/f'{s}_student.npz' for s in ('dev','test')]}


if __name__=='__main__':
    for name,files in raw().items():
        assert all(f.with_suffix('.json').exists() for f in files)
        archive(name,files)
