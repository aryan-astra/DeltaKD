"""Pack the new validation states separately for reliable transfer."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from features import ROOT, js
from items import sha


def main():
    for role in ('student','teacher'):
        src = ROOT/f'reserved_{role}.npz'
        assert sha(src) == js(src.with_suffix('.json'))['output']
        dest = Path('reserved_'+role+'.zip')
        if not dest.exists():
            with ZipFile(dest,'x',compression=ZIP_DEFLATED,compresslevel=1) as z:
                z.write(src)
        with ZipFile(dest) as z:
            assert sha256(z.read(src.as_posix())).hexdigest() == sha(src)
        print(dest,dest.stat().st_size,sha(dest))


if __name__ == '__main__':
    main()
