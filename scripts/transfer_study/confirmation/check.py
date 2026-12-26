"""Build and check a text-free verification package. Run only after the lock and main grading."""
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd

from confirmation.common import CODE, FOLDER, REPORT, bind, cohorts, check, digest, read, save
from confirmation.seal import open_sealed, LOCK
from confirmation.grade import decision, strata
from confirmation.verify import TESTS

OUT = FOLDER/"verification"
SEED = 837921


def build():
    rows,g,y=open_sealed()
    proof=read(REPORT/"decisions.json")
    check(proof["outputs"])
    assert proof["lock"]==digest(LOCK)
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    cells=strata(g,y)
    order=np.concatenate([rng.permutation(i) for i in cells])
    assert len(np.unique(order))==len(rows)
    store={}
    for pool in cohorts():
        for k in ("adaptive",*TESTS):
            correct=decision(pool,k)==y
            bits=np.packbits(correct[:,:,order],axis=2)
            assert np.array_equal(correct[:,:,order],np.unpackbits(bits,axis=2,count=len(y)))
            store[pool+"_"+k]=bits
    np.savez(OUT/"bits.npz",**store)
    shutil.copyfile(CODE/"verify.py",OUT/"verify.py")
    entries={}
    for r in pd.read_csv(REPORT/"planned.csv").itertuples():
        name="|".join((r.pool,r.left,r.right,r.source))
        assert name not in entries
        entries[name]=dict(difference=r.difference,passed=bool(r.passed),
              limits=[r.fixed_adj_lo,r.fixed_adj_hi,r.crossed_adj_lo,r.crossed_adj_hi])
    assert len(entries)==20
    save(OUT/"spec.json",dict(bits=digest(OUT/"bits.npz"),lock=proof["lock"],cells=list(map(len,cells)),
                               expected=entries,method="Equal weights for six source-by-label strata"))
    print("Packed",len(entries),"paired comparisons",flush=True)


def release():
    assert digest(OUT/"verify.py")==digest(CODE/"verify.py")
    assert read(OUT/"spec.json")["bits"]==digest(OUT/"bits.npz")
    result=read(OUT/"verification.json")
    assert result["all_point_estimates_match"] and result["contrasts"]==20 and result["reps"]==20000
    files=[OUT/k for k in ("verify.py","spec.json","bits.npz","verification.json","validation.csv")]
    files.extend([CODE/"CHECK.md",REPORT/"planned.csv"])
    package=FOLDER/"Check-Confirmation.zip"
    with zipfile.ZipFile(package,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:
            z.write(p,arcname=p.name)
    with zipfile.ZipFile(package) as z:
        assert not z.testzip()
        for p in files:
            assert z.read(p.name)==p.read_bytes()
    for path,new in (("validation.csv","independent.csv"),("verification.json","independent.json"),
                     ("independent_draws.npz","independent_draws.npz")):
        shutil.copyfile(OUT/path,REPORT/new)
    save(REPORT/"release_check.json",dict(name=package.name,bytes=package.stat().st_size,
          sha256=digest(package),files=bind(files),decisions=result["all_pass_decisions_match"]))
    print(package,digest(package),result,flush=True)


if __name__=="__main__":
    {"build":build,"release":release}[sys.argv[1]]()
