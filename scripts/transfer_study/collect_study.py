"""Build checked evidence archives after the run. Raw text and models stay private."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
from evidence import pack
from restore_study import fingerprint
from registry import LOCK, read

PG = Path("grades")
SMALL = ("DeltaKD20.ipynb","DeltaKD20.zip","ChoiceCheck.zip","DeltaKD-Check.zip")
EXTRA = ("panel.zip", *SMALL[1:])
BASE = ("final_evidence.zip", "student_eval.zip", "teacher_states.zip", "previous.zip", "science_history.zip")


def verify_lock():
    for path in (LOCK, "mc/pinned.json", "blind/panel.json", "out/supplementary.json"):
        spec = read(path)
        assert all(fingerprint(p)==h for p,h in spec.get("files",spec).items()), path
    assert read(PG/"audit.json")["proof"]==fingerprint(LOCK)
    assert read("mc/summary/audit.json")["pinned"]==fingerprint("mc/pinned.json")


def group():
    verify_lock()
    # Split bootstrap arrays to limit individual cloud transfer sizes.
    samples = sorted(PG.glob("*.npz")) + [Path("recheck/independent_draws.npz")]
    part, num = [], 1
    for p in samples:
        if part and sum(q.stat().st_size for q in part)+p.stat().st_size>95_000_000:
            pack("grading_arrays_"+str(num),part)
            num+=1
            part=[]
        part.append(p)
    pack("grading_arrays_"+str(num),part)
    tables = list(PG.glob("*.csv")) + list(PG.glob("*.json"))
    mc = Path("mc/summary")
    tables += list(mc.glob("*.csv"))+list(mc.glob("*.json"))
    pack("tables", tables+["blind/predictions.json","blind/panel.json","mc/pinned.json",
                           "out/supplementary.json","mc/release.json","out/latency.csv","out/latency.json",
                           "recheck/verification.json","recheck/independent.csv","fit/environment.json",
                           *Path("charts").glob("*.svg"), *Path("charts").glob("*.png")])
    sources = [*Path(".").glob("*.py"),*Path(".").glob("*.md"),*Path(".").glob("*.log")]
    for folder in ("figures","choice","package","answers"):
        sources.extend(Path(folder).glob("*.py"))
        sources.extend(Path(folder).glob("*.md"))
    sources.extend(["package/versions.txt","package/models.json","answers/proof.json","fit/environment.json"])
    sources = [p for p in sources if str(p) not in ("bundle_all5.log","inventory5.log")]
    pack("code_logs",sources)
    print("Arrays, logs, summary and charts archived",flush=True)


def verify_zips():
    covered = set()
    listing = {}
    sets = {p.with_suffix("").with_suffix(".zip"):read(p) for p in Path(".").glob("*.index.json")}
    for k in EXTRA:
        sets[Path(k)] = {}
    assert all(p in sets for p in Path(".").glob("*.zip"))
    for file,d in sorted(sets.items()):
        sha = fingerprint(file)
        if d:
            assert sha==d["sha256"] and file.stat().st_size==d["bytes"]
        with zipfile.ZipFile(file) as buf:
            assert len(buf.namelist())==len(set(buf.namelist()))
            if d:
                entries = json.loads(buf.read("CONTENTS.json"))
                assert set(entries)==set(buf.namelist())-{"CONTENTS.json"}
                assert len(entries)==d["files"]
                for name,record in entries.items():
                    assert buf.getinfo(name).file_size==record["bytes"]
                    if Path(name).exists() and fingerprint(name)==record["sha256"]:
                        covered.add(name)
            elif file.name=="panel.zip":
                assert not buf.testzip()
                for name in buf.namelist():
                    if Path(name).exists() and hashlib.sha256(buf.read(name)).hexdigest()==fingerprint(name):
                        covered.add(name)
            else:
                assert not buf.testzip()
        listing[file.name]=dict(sha256=sha,bytes=file.stat().st_size)
    return covered, listing


def verify():
    verify_lock()
    covered, listing = verify_zips()
    # Original input archives exist locally under their project paths. Record exact digests.
    by_input = {}
    for p in BASE:
        old = Path("..")/p
        by_input[p] = dict(sha256=fingerprint(old),bytes=old.stat().st_size)
        with zipfile.ZipFile(old) as z:
            for n in z.namelist():
                if n.startswith("run/") and Path(n).is_file() and n not in covered:
                    if hashlib.sha256(z.read(n)).hexdigest()==fingerprint(n):
                        covered.add(n)
    required = set(read(LOCK)["files"]) | set(read("mc/pinned.json")) | set(read("blind/panel.json")["files"])
    required.update({"blind/predictions.json","blind/panel.json","mc/pinned.json"})
    required.update(str(p) for base in ("grades","mc/summary","fit","out","seeds","charts")
                    for p in Path(base).rglob("*") if p.is_file() and not p.is_symlink() and
                    "__pycache__" not in str(p))
    missed = sorted(required-covered)
    if missed:
        print("Completing coverage",len(missed),missed[:12],flush=True)
        assert not any(Path(p).is_symlink() for p in missed)
        pack("other_records",missed)
        # Preserve records already verified against the separately stored base inputs.
        supplemental, listing = verify_zips()
        covered.update(supplemental)
        assert required<=covered, sorted(required-covered)[:12]
    listing[SMALL[0]]=dict(sha256=fingerprint(SMALL[0]),bytes=Path(SMALL[0]).stat().st_size)
    report = dict(bundles=listing, base_inputs=by_input,
                  prediction_lock=fingerprint(LOCK),choice_lock=fingerprint("mc/pinned.json"),
                  records_required=len(required),records_covered=len(required & covered),
                  archive_bytes=sum(v["bytes"] for v in listing.values()))
    Path("inventory.json").write_text(json.dumps(report, sort_keys=True, indent=2))
    print("All required records covered",len(required),len(listing),report["archive_bytes"],flush=True)


if __name__=="__main__":
    {"group":group, "verify":verify}[sys.argv[1]]()
