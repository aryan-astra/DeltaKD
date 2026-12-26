"""Matched adapter replications. Import the exact four-arm trainer from the archive."""
import json
import os
from pathlib import Path
import sys

from restore_study import fingerprint

ORIGINAL = 281994
EXTRA = (491031, 491032, 491033, 491034)
SEEDS = (ORIGINAL, *EXTRA)
ARMS = ("labels", "scores", "features", "shuffle")


def model_dir(seed):
    return Path("run") if seed == ORIGINAL else Path("seeds") / str(seed) / "run"


def link(src, dst):
    if dst.exists():
        assert dst.samefile(src)
    else:
        dst.symlink_to(src.resolve())


def replicate(seed):
    import train
    assert train.ARMS == ARMS and seed in EXTRA
    base = Path.cwd()
    chosen = model_dir(seed) / "selection.json"
    if chosen.exists():
        print("Complete", seed)
        return
    path = chosen.parent.parent
    (path / "run").mkdir(parents=True, exist_ok=True)
    for item in ("prefix.py", "adapter.py", "train.py", "sample.py", "teacher.py",
                 "PLAN.md", "projection.npz", "train.npy", "reverse.npy", "dev.npy"):
        link(base / item, path / item)
    for item in ("train.json", "dev.json", "train_teacher.npz", "manifest.json"):
        link(base / "run" / item, path / "run" / item)
    applied = json.loads(Path("fit/prefix_audit.json").read_text())
    for k, audit in applied.items():
        assert audit["identical_archive"]
        assert audit["prefix_sha256"] == fingerprint(k + ".npy")
        for ext in ("npz", "json"):
            item = f"{k}_student.{ext}"
            link(base / "run" / item, path / "run" / item)
    train.SEED = seed
    print("Matched replication", seed, flush=True)
    try:
        os.chdir(path)
        train.main()
    finally:
        os.chdir(base)
    records = json.loads(chosen.read_text())
    for model in records["models"].values():
        assert model["digest"] == fingerprint(path / model["checkpoint"])
    print("Finished", seed, fingerprint(chosen), flush=True)


if __name__ == "__main__":
    replicate(int(sys.argv[1]))
