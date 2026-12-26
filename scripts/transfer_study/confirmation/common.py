"""File boundaries for the independent component-level confirmation."""
import hashlib
import json
from pathlib import Path

import numpy as np


FOLDER = Path("replication")
DATA = FOLDER / "cases"
CACHE = FOLDER / "cache"
PRED = FOLDER / "decisions"
REPORT = FOLDER / "results"
CODE = Path("confirmation")
GROUPS = ("qqp","paws","redis")
LEVELS = (16,64,256)
SEEDS = tuple(range(61002,61034))
FIRST = "684f7fe1e03da96f27334c015cca2668d80bfe6150eb0176d85eacde864df464"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path)
    with path.open("x") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)


def bind(files):
    return {str(p):digest(p) for p in sorted(map(Path,files))}


def check(ledger):
    bad=[p for p,h in ledger.items() if not Path(p).is_file() or digest(p)!=h]
    if bad:
        raise ValueError("File check failed for "+repr(bad[:10]))


def cohorts():
    m=read(DATA/"selection.json")
    return ("existing", *m["pools"])


def domains(items):
    return np.array([GROUPS.index(r["domain"]) for r in items],dtype="int64")


def check_key():
    meta=read(DATA/"selection.json")
    check(meta["files"])
    assert meta["original"]==digest("blind/predictions.json")==FIRST
    assert meta["plan"]==digest(CODE/"PLAN.md")
    return meta
