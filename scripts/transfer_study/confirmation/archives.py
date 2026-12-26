"""Write standalone private proof archives. Never put cached data or raw examples in Git."""
import json
from pathlib import Path
import sys
import zipfile

from evidence import pack
from confirmation.common import (DATA,CACHE,CODE,PRED,FOLDER,REPORT, cohorts, digest,
                                 bind,check,check_key, read,save)

DEST = FOLDER/"archives"


def bundle(name,paths):
    DEST.mkdir(exist_ok=True)
    paths=sorted(set(map(Path,paths)))
    assert all(p.is_file() and not p.is_symlink() for p in paths)
    pack(str(DEST/name),paths)
    with zipfile.ZipFile(DEST/(name+".zip")) as z:
        ledger=json.loads(z.read("CONTENTS.json"))
        assert set(ledger)==set(map(str,paths))
        check({k:r["sha256"] for k,r in ledger.items()})


def fitted():
    check_key()
    for pool in cohorts():
        check(read(PRED/f"{pool}_export.json")["files"])
    bundle("training_and_cohort",[*(DATA.glob("*.json")),*PRED.glob("*.npz"),
        *PRED.glob("*_weights.json"),*PRED.glob("*_export.json"),
        *CACHE.glob("pool_*_student.*"),*CACHE.glob("pool_*_reverse.*")])
    bundle("teacher_training",[CACHE/"pool_1_teacher.npz",CACHE/"pool_1_teacher.json"])


def predictions(which):
    bundle("held_"+which,[CACHE/f"held_{which}.npz",CACHE/f"held_{which}.json"])
    for pool in cohorts():
        report=PRED/(pool+"_"+which+".json")
        row=read(report)
        check(row["files"])
        paths=[PRED/pool/(k+".npy") for k in row["methods"]]
        for j in range(0,len(paths),3):
            bundle(f"{pool}_{which}_{j//3+1}",paths[j:j+3]+[report])


def outputs():
    bundle("sensitivity",[CACHE/"sensitivity_check.meta",CACHE/"sensitivity.npz",CACHE/"witnesses.csv",
           CACHE/"pooled.npz",CACHE/"pooled.meta"])
    bundle("tables",[p for p in REPORT.iterdir() if p.suffix in (".csv",".json",".png",".svg")]+
           [FOLDER/"lock.json",DATA/"selection.json"])
    bundle("statistics",REPORT.glob("*.npz"))
    bundle("reproduction",[*CODE.glob("*.py"),*CODE.glob("*.md"),*Path("lab").glob("*.py"),
           *[Path(p+".log") for p in ("locked6","grade6","audit6","recheck6","verified6","checkzip6")
             if Path(p+".log").is_file()], *[p for p in Path(".").glob("*6.log")
           if p.read_text(errors="replace").rstrip().split("\n")[-1].startswith("exit=")],
           FOLDER/"lock.json",Path("fit/environment.json")])


def inventory():
    covered={}
    listings={}
    for path in sorted(DEST.glob("*.zip")):
        info=read(path.with_suffix(".index.json"))
        assert info["bytes"]==path.stat().st_size and info["sha256"]==digest(path)
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            files=json.loads(z.read("CONTENTS.json"))
            assert len(files)==info["files"] and len(z.namelist())==len(files)+1
            for f,entry in files.items():
                assert z.getinfo(f).file_size==entry["bytes"]
                if f in covered:
                    assert covered[f]==entry["sha256"]
                covered[f]=entry["sha256"]
        listings[path.name]=dict(bytes=info["bytes"],sha256=info["sha256"],members=info["files"])
    required={str(p) for root in (DATA,CACHE,PRED,REPORT,CODE) for p in root.rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    required.add(str(FOLDER/"lock.json"))
    required.update(str(f) for f in Path("lab").glob("*.py"))
    assert not required-set(covered),sorted(required-set(covered))
    check({k:v for k,v in covered.items() if k in required})
    lock=read(FOLDER/"lock.json")
    check(lock["files"])
    extras=[FOLDER/"Check-Confirmation.zip", *[f for f in (FOLDER/"lab").glob("*")
           if f.is_file() and f.suffix in (".npz",".ipynb",".json",".zip")]]
    assert len(extras)>=7
    for f in extras:
        listings[f.name]=dict(bytes=f.stat().st_size,sha256=digest(f))
    save(FOLDER/"inventory.json",dict(bundles=listings,covered=len(covered),required=len(required),
             lock=digest(FOLDER/"lock.json"),original=digest("blind/predictions.json"),
             total_bytes=sum(v["bytes"] for v in listings.values())))
    print("Archive coverage verified",len(listings),len(required),flush=True)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        if arg in ("student","teacher"):
            predictions(arg)
        else:
            {"training":fitted,"outputs":outputs,"inventory":inventory}[arg]()
