"""Write integrity-checked private bundles on Colab. Never add them to Git."""
import json
from pathlib import Path
import sys
import zipfile
from restore_study import fingerprint


def pack(name, paths, standalone=()):
    dest = Path(name + ".zip")
    report = dest.with_suffix(".index.json")
    if report.exists():
        assert json.loads(report.read_text())["sha256"] == fingerprint(dest)
        return
    files = sorted(set(Path(p) for p in paths if Path(p).is_file() and not Path(p).is_symlink()))
    assert files
    for p in files:
        assert not p.is_absolute() and ".." not in p.parts
    manifest = {str(p): dict(bytes=p.stat().st_size, sha256=fingerprint(p)) for p in files}
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as f:
        for p in files:
            f.write(p)
        f.writestr("CONTENTS.json", json.dumps(manifest, indent=2, sort_keys=True))
    with zipfile.ZipFile(dest) as f:
        assert not f.testzip() and len(f.namelist()) == len(files) + 1
    info = dict(name=dest.name, bytes=dest.stat().st_size, sha256=fingerprint(dest), files=len(files))
    report.write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def main(key):
    if key == "seeds":
        from replicate import EXTRA, model_dir
        assert all((model_dir(k) / "selection.json").is_file() for k in EXTRA)
        assert "exit=0" in Path("replicate.log").read_text()
        pack(key, [*Path("seeds").rglob("*"), "replicate.py", "replicate.log", "restore_study.py",
                   "fit/prefix_audit.json", "fit/lm_head.npy", "reprime.py", "reprime.log", "pull.log"])
    elif key == "heads":
        pack(key, [*Path("fit").glob("supervised*"), *Path("out").glob("*nli*"),
                   "fit/nli_classifier.npz", "fit/identities.json", "nli.py", "nli5.log", "dev_ridge.py",
                   "ridge5.log", "student_space.py", "extra_models.py", "extra5.log"])
    elif key == "large":
        assert Path("out/dev_large.json").exists()
        pack(key, [*Path("out").glob("*_large.*"), "large.py", "extra_models.py", "larger5.log"])
    elif key == "pilot":
        files = sorted(Path("fit").glob("pilot_*.npz")) + sorted(Path("fit").glob("rich_*.npz"))
        for i in range(0, len(files), 3):
            pack(f"search_{1 + i//3}", [p.with_suffix(e) for p in files[i:i+3] for e in (".npz", ".csv")])
    else:
        raise ValueError(key)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        main(key)
