"""Partition the independent choice experiment into resumable, private downloads."""
from pathlib import Path
from evidence import pack
import sys
from components import read
from restore_study import fingerprint

ROOT = Path("mc")
GROUPS = ("qasc", "csqa", "social")


def capture(role):
    path = ROOT / "cache"
    for split in ("train", "validation"):
        data = [path / f"{role}_{g}_{split}.npz" for g in GROUPS]
        assert all(fingerprint(p) == read(p.with_suffix(".json"))["sha256"] for p in data)
        pack("mc_"+role+"_"+split, data+[p.with_suffix(".json") for p in data] +
             ([path / f"{role}_letters.npz"] if split=="train" else []))


def answers():
    assert all(fingerprint(p)==d for p, d in read(ROOT/"pinned.json").items())
    for depth in (20, 28):
        for g in GROUPS:
            files = list((ROOT / "scores").glob(f"{g}_{depth}_*.npz"))
            assert len(files) == 9
            pack(f"mc_{g}_{depth}", files+list((ROOT/"weights").glob(f"{g}_{depth}.*")))
    pack("mc_study", [*ROOT.glob("*.json"), *(ROOT/"scores").glob("*_teacher.npz"),
         *(ROOT/"scores").glob("*_student.npz"), *(ROOT / "summary").glob("*"),
         *Path("choice").glob("*.py"), "choice/PLAN.md"])


if __name__ == "__main__":
    for item in sys.argv[1:]:
        if item == "answers":
            answers()
        else:
            assert item in ("student", "teacher")
            capture(item)
