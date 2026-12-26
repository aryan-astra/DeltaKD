"""Extend the prospective prediction index to supplementary diagnostics without grading."""
from pathlib import Path
import json

import numpy as np

from restore_study import fingerprint
from registry import LOCK, MAIN, N, read, keep
from student_space import BUDGETS, REPEATS, groups
from random_labels import select
from rotate_control import FAMILIES
from rotation_grade import check
from factor_fit import ROLES
from one_by_one import DEST
from items import save


def supplements():
    files = ["SOURCES.md","SAMPLING.md","SPECTRUM.md","DESIGN.md","LOCK.md"]
    info = read("out/source_swap/index.json")
    assert info["plan"]==fingerprint("SOURCES.md")
    assert set(info["cells"])=={a+"_"+b for a in ROLES for b in ROLES}
    total = 0
    for name,row in info["cells"].items():
        if "original" in row:
            assert row["hash"]==fingerprint(row["original"]) and row["error"]<1e-8
        else:
            assert row["hash"]==fingerprint(row["file"])
            assert row["sha256"]==fingerprint(row["prediction"]) and row["dev_fold_err"] < 1e-8
            with np.load(row["prediction"]) as f:
                assert f["panel"].shape==(3,32,N) and np.isfinite(f["panel"]).all()
                total += 96
    assert total == 7*96
    files.extend(["out/source_swap/index.json","out/unsorted/index.json","out/spectrum/index.json"])
    assert all(fingerprint(p)==h for p,h in read("out/unsorted/index.json").items())
    with np.load("fit/unsorted/indices.npz") as f:
        assert all(np.array_equal(f[str(n)],p) for n,p in select(groups("train")).items())
    m = 0
    for file in Path("out/unsorted").glob("*.npz"):
        with np.load(file) as f:
            a = f["margin"]
            assert a.shape[1]==N and np.isfinite(a).all()
            m += len(a)
    assert m==321
    total+=m
    j = check()
    assert j["replay_change"]<1e-8
    total+=len(j["records"])*len(BUDGETS)*len(REPEATS)
    report = read(DEST.with_suffix(".json"))
    assert report["sha256"]==fingerprint(DEST) and report["head"]==fingerprint("package/delta20.npz")
    with np.load(DEST) as f:
        assert f["margin"].shape==(N,) and np.isfinite(f["margin"]).all()
    total+=1
    assert total==1570 and not LOCK.exists()
    body = dict(additional=total, files={p:fingerprint(p) for p in sorted(files)})
    guard = Path("out/supplementary.json")
    if guard.exists():
        assert read(guard)==body
    else:
        save(guard,body)
    print("Verified additional prediction vectors",total,fingerprint(guard))


if __name__=="__main__":
    supplements()
    keep()
