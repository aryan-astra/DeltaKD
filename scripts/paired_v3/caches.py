"""Store raw activations separately from scores for transfer from Colab."""
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
from hashlib import sha256
from items import sha
from fit3 import check_caches


def main():
    check_caches()
    for role in ('student', 'teacher'):
        dest = Path(role+'_features.zip')
        files = [Path('results')/f'{split}_{role}.npz' for split in ('source','adapt','blind')]
        if not dest.exists():
            with ZipFile(dest, 'x', compression=ZIP_DEFLATED, compresslevel=1) as z:
                for p in files:
                    z.write(p)
        with ZipFile(dest) as z:
            for p in files:
                assert sha256(z.read(p.as_posix())).hexdigest() == sha(p)
        print(dest, dest.stat().st_size, sha(dest))


if __name__ == '__main__':
    main()
