"""Restore the pinned training release on Colab, keeping old grades separate."""
from pathlib import Path
from hashlib import sha256
import json
import zipfile
import sys

FILES = {
    "final_evidence.zip": "d2c9f4ee5a7ceb4dd3e7cf2f92cba26429592de4127ec8c38f425fc6ef53ed52",
    "student_fit.zip": "340c06a89bb6ba76eafc023910a7c9dc7912689fd9cbac7f2d33c97a6d3c780c",
    "student_eval.zip": "42abf60adf92762599de9663f3ceaea7300b95a4890e93f224e9414f6616596f",
    "teacher_states.zip": "1dbb15faf59119d4b6bf610a76430dbee16fa8ce11ef868c6e00dce31196124b",
    "previous.zip": "f2ce7fa9657d5c29f63f237da4e41e9c2760b394901bb1a23bb4e51cf1a097ec",
}


def fingerprint(p):
    h = sha256()
    with Path(p).open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def install():
    for name in sys.argv[1:] or FILES:
        p = Path("..") / name
        assert fingerprint(p) == FILES[name], name
        if name == "previous.zip":
            continue
        with zipfile.ZipFile(p) as z:
            for member in z.namelist():
                dst = Path(member)
                assert not dst.is_absolute() and ".." not in dst.parts
                if dst.exists():
                    assert dst.read_bytes() == z.read(member), member
                else:
                    z.extract(member)
            print(name, len(z.namelist()), "verified", flush=True)
    for d in ["out", "blind", "fit", "seeds", "grades", "package"]:
        Path(d).mkdir(exist_ok=True)


if __name__ == "__main__":
    install()
