"""Restore the private saved experiment on Colab into a new, separate directory.

Requires local copies of the project archives in the documented Colab layout.
Verifies the two inventories and file paths before restoring any code or data.
Does not execute restored code or change the input archives.
"""
from pathlib import Path, PurePosixPath
import argparse
from hashlib import file_digest
import json
import shutil
import zipfile


PRIMARY="2de08b6c47c121b7b73e1ebd9dc0b4846de1166b4580317accd6af1027bd8c2e"
FIRST="684f7fe1e03da96f27334c015cca2668d80bfe6150eb0176d85eacde864df464"
SECOND="2e0ad686a807b868f8f23289f29b505ee2b746ae276ca49d882f65b5079e0ad9"
DEMOS={"DeltaKD20.zip","ChoiceCheck.zip","DeltaKD-Check.zip","Check-Confirmation.zip",
       "Compare-DeltaKD.zip"}


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def safe(name):
    p=PurePosixPath(name)
    require(name and name!="." and not p.is_absolute() and ".." not in p.parts and
            str(p)==name and "\\" not in name and ":" not in name,"Unsafe path "+name)
    return p


def inventory(root,pin):
    p=root/"inventory.json"
    require(p.is_file() and digest(p)==pin,"Inventory mismatch "+str(p))
    return json.loads(p.read_text())


def verify(root,spec):
    for name,meta in spec.items():
        path=root/safe(name)
        require(path.is_file() and path.stat().st_size==meta["bytes"] and
                digest(path)==meta["sha256"],"Archive mismatch "+str(path))


def manifest(path):
    """Different locks are maps or have an explicit files field."""
    info=json.loads(path.read_text())
    return info.get("files",info)


def validate(out,complete):
    first=out/"blind/predictions.json"
    require(digest(first)==FIRST,"Unexpected original prediction manifest")
    locks=[first,out/"mc/pinned.json",out/"blind/panel.json",out/"out/supplementary.json"]
    if complete:
        second=out/"replication/lock.json"
        require(digest(second)==SECOND,"Unexpected replication manifest")
        locks.append(second)
        for name,key in (("decisions","outputs"),("bands","files"),("extended_check","files")):
            p=out/"replication/results"/(name+".json")
            row=json.loads(p.read_text())
            require(row["lock"]==SECOND,"Inconsistent "+name)
            for f,d in row[key].items():
                require(digest(out/safe(f))==d,"Result mismatch "+f)
        detail=json.loads((out/"replication/results/class_check.json").read_text())
        require(detail["first"]==FIRST and detail["second"]==SECOND,"Class analysis inputs changed")
        for f,d in detail["outputs"].items():
            require(digest(out/safe(f))==d,"Class table mismatch "+f)
    checked={}
    for lock in locks:
        for name,sha in manifest(lock).items():
            if name not in checked:
                checked[name]=digest(out/safe(name))
            require(checked[name]==sha,"Locked member mismatch "+name)
    return len(checked)


def unpack(zpath,out,versions,base=False):
    with zipfile.ZipFile(zpath) as z:
        names=z.namelist()
        require(len(names)==len(set(names)),str(zpath)+" has duplicate members")
        for item in z.infolist():
            if item.is_dir() or item.filename=="CONTENTS.json":
                continue
            name=item.filename
            rel=safe(name)
            # Primary code snapshots can contain an earlier partial copy of a later job's log.
            # Restore both log streams, retaining their complete contents in separate folders.
            if zpath.name=="reproduction.zip" and rel.suffix==".log":
                rel=PurePosixPath("replication","logs")/rel
                name=str(rel)
            if base and rel.parts[0]!="run":
                continue
            dest=out/rel
            if name in versions:
                with z.open(item) as src:
                    require(file_digest(src,"sha256").hexdigest()==versions[name],
                            "Conflicting versions of "+name+" in "+str(zpath))
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open("xb") as f,z.open(item) as src:
                shutil.copyfileobj(src,f)
            versions[name]=digest(dest)


def restore(root,out,pin=None):
    require(Path("/content").is_dir(),"Run on a Colab runtime")
    require(not out.exists() and not out.is_symlink(),"Choose a new destination directory")
    primary=inventory(root,PRIMARY)
    require(primary["prediction_lock"]==FIRST,"Unexpected experiment")
    verify(root,primary["bundles"])
    verify(root,primary["base_inputs"])
    indices=[(root,primary)]
    if pin:
        r=root/"confirmation"
        more=inventory(r,pin)
        require(more["lock"]==SECOND and more["original"]==FIRST,"Unexpected replication")
        verify(r,more["bundles"])
        indices.append((r,more))
    print("Verified saved inputs and archives",flush=True)
    out.mkdir()
    versions={}
    for folder,inv in indices:
        for file in sorted(inv["bundles"]):
            path=folder/safe(file)
            if file.endswith(".zip") and file not in DEMOS:
                unpack(path,out,versions)
    for file in ("final_evidence.zip","student_eval.zip","teacher_states.zip"):
        unpack(root/file,out,versions,base=True)
    print("Restored",len(versions),"unique files",flush=True)
    print("Verified",validate(out,bool(pin)),"distinct locked files",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--confirmation-sha256")
    args=parser.parse_args()
    restore(args.source,args.destination,args.confirmation_sha256)
