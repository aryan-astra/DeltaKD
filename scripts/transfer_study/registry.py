"""Central model registry for frozen scores and comparisons, with no access to test answers."""
import json
from pathlib import Path
import numpy as np

from replicate import SEEDS, ARMS
from restore_study import fingerprint
from student_space import BUDGETS, REPEATS

MAIN = ("qqp", "paws", "redis")
OTHER = ("mqp", "stsh", "pit", "opus")
N = 17806
ADAPTERS = Path("out/adapter")
HEADS = Path("out/answers")
LIVE = Path("out/live")
DIR = Path("grades")
LOCK = Path("blind/predictions.json")


def read(p):
    return json.loads(Path(p).read_text())


def paths():
    # Yield one matrix per named method. Rows are paired fits, columns are fixed items.
    for p in sorted((HEADS / "low").glob("*.npz")):
        with np.load(p) as f:
            score, swap = f["panel"], f["inverted"]
            assert score.shape == swap.shape == (3, 32, N)
            for j, budget in enumerate(BUDGETS):
                yield f"low/{p.stem}/{budget}", score[j], swap[j]
    for p in sorted((HEADS / "full").glob("*.npz")):
        with np.load(p) as f:
            yield f"full/{p.stem}", f["panel"], f["inverted"]
    for arm in (*ARMS, "frozen"):
        seed_list = SEEDS if arm != "frozen" else [0]
        for how in ["direct", "adj", "matched", "ordered"]:
            a = []
            for seed in seed_list:
                with np.load(ADAPTERS / f"{seed}_{arm}.npz") as scores:
                    a.append(scores[how])
            yield f"adapter/{arm}/{how}", np.stack(a), None
    with np.load(HEADS / "references.npz") as f:
        for name in sorted(f.files):
            yield f"ref/{name}", f[name][None], None
    for name in ("delta20", "ordered25"):
        with np.load(LIVE / (name+".npz")) as f:
            yield "live/"+name, f["live"][None], None


def keep():
    # Lock all scored cases, the source of each fit, exact weights, and analysis scripts.
    panel = read("blind/panel.json")
    assert all(fingerprint(p) == h for p, h in panel["files"].items())
    assert fingerprint("blind/panel.json").startswith("b8f6e4655fffa793")
    files = {Path("blind/panel.json"), Path("blind/cases.json"), Path("LOCK.md")}
    for folder in ("out", "fit", "package", "seeds"):
        for p in Path(folder).rglob("*"):
            if p.is_symlink() or not p.is_file() or "__pycache__" in str(p):
                continue
            if p.suffix in (".npz", ".json", ".npy", ".safetensors", ".csv", ".py", ".txt"):
                files.add(p)
    for k in ["train", "dev", "reverse"]:
        files.add(Path(f"run/{k}_student.npz"))
    files.update(Path("run").glob("*.safetensors"))
    files.update(Path(k) for k in ("run/selection.json", "run/train_teacher.npz",
                                  "run/train.json", "run/dev.json", "speed.py"))
    for p in Path(".").glob("*.py"):
        files.add(p)
    for f in ("low", "full"):
        info = read(f"fit/{f}.json")
        assert len(info["models"]) == (24 if f == "low" else 19)
        for name, h in info["models"].items():
            assert fingerprint(Path("fit") / f / name) == h
    assert all(fingerprint(p) == h for p, h in read(HEADS / "linear.json")["files"].items())
    assert len(list(ADAPTERS.glob("*.npz"))) == 21
    for p in ADAPTERS.glob("*.npz"):
        assert read(p.with_suffix(".json"))["scores"] == fingerprint(p)
    counts = {}
    for key, s, rev in paths():
        assert s.shape[1] == N and np.isfinite(s).all() and key not in counts
        if rev is not None:
            assert s.shape == rev.shape and np.isfinite(rev).all()
        counts[key] = len(s)
    assert len(counts) == 72 + 19 + 20 + 11 + 2, len(counts)
    for name, origin, sub in [("delta20", "low/aligned", (1, 0)), ("ordered25", "full/ordered25", 0)]:
        path = LIVE / (name+".npz")
        assert fingerprint(path) == read(path.with_suffix(".json"))["sha256"]
        with np.load(path) as a, np.load(HEADS / (origin+".npz")) as b:
            assert np.allclose(a["cached"], b["panel"][sub], atol=1e-8, rtol=0.)
    info = dict(models=counts, total_fits=sum(counts.values()), rows=N,
                files={str(p): fingerprint(p) for p in sorted(files)})
    with LOCK.open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2)
    print("Locked", len(counts), info["total_fits"], len(files), fingerprint(LOCK))


if __name__ == "__main__":
    keep()
