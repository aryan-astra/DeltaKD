"""Refuse to score the external questions until all systems are reproducibly pinned."""
from pathlib import Path
import numpy as np
from choice.data import ROOT, DATASETS, COUNT
from choice.fit import CONDITIONS
from components import read
from items import save
from restore_study import fingerprint
from student_space import REPEATS, BUDGETS

LOCK = ROOT / "pinned.json"


def verify():
    assert fingerprint(ROOT / "release.json").startswith("e28c88cd97344d00")
    release = read(ROOT / "release.json")
    assert all(fingerprint(k) == h for k, h in release["files"].items())
    for g, (_, _, k) in DATASETS.items():
        n = release["counts"][g+"_validation"]["kept"]
        for role in ("student", "teacher"):
            for phase in ("train", "validation"):
                p = ROOT / "cache" / f"{role}_{g}_{phase}.npz"
                assert fingerprint(p) == read(p.with_suffix(".json"))["sha256"]
            with np.load(ROOT / "scores" / f"{g}_{role}.npz") as z:
                for key in ("raw", "raw_second", "centered", "centered_second"):
                    assert np.isfinite(z[key]).all() and z[key].shape == (n, k)
        for depth in (20, 28):
            p = ROOT / "weights" / f"{g}_{depth}.npz"
            info = read(p.with_suffix(".json"))
            assert info["params_sha256"] == fingerprint(p)
            assert max(info["stationarity"].values()) < 1e-7
            assert max(info["teacher_err"]+info["student_err"]) < 5e-4
            with np.load(p) as z:
                for selection, seed in zip(z["draw_order"], REPEATS, strict=True):
                    assert np.array_equal(selection, np.random.default_rng(seed).permutation(COUNT))
            for r in CONDITIONS:
                with np.load(ROOT / "scores" / f"{g}_{depth}_{r.method}.npz") as z:
                    for view in ("original", "rotated"):
                        vals = z[view]
                        assert vals.shape == (len(BUDGETS), len(REPEATS), n, k)
                        assert np.isfinite(vals).all() and abs(vals.sum(axis=-1)).max() < 1e-6


def main():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    assert Path("choice/evaluate.py").is_file()
    verify()
    files = [*Path("choice").glob("*.py"), Path("choice/PLAN.md"), Path("student_space.py"),
             Path("views.py"), Path("transfer.py"), Path("intervals.py"), *ROOT.glob("*.json")]
    for folder in ("weights", "scores", "cache"):
        files.extend(p for p in (ROOT/folder).iterdir() if p.is_file())
    save(LOCK, {str(p): fingerprint(p) for p in sorted(set(files)) if p != LOCK})
    print("Pinned choice study", len(files), fingerprint(LOCK))


if __name__ == "__main__":
    main()
