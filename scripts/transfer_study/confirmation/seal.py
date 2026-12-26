"""Freeze the entire independent experiment before enabling any outcome inspection."""
from pathlib import Path
import time

import numpy as np
from confirmation.common import (FOLDER, DATA, CACHE, PRED, REPORT, CODE, SEEDS, LEVELS, check, digest,
                                  read, save, check_key, bind, cohorts, domains)
from confirmation.score import ALL
from confirmation.compile import RELEASE

LOCK = FOLDER/"lock.json"


def check_inputs():
    config=check_key()
    raw=read(DATA/"held.json")
    assert len(raw)==config["held"] and all("y" not in r and "label" not in r for r in raw)
    assert len({r["group"] for r in raw})==len(raw)
    assert config["script"]==digest(CODE/"draw.py")
    required={"pool_1_student","pool_1_reverse","pool_1_teacher","held_student","held_teacher"}
    assert required=={p.stem for p in CACHE.glob("*.json")}
    files=list(DATA.glob("*.json"))+list(CACHE.glob("*.*"))+list(PRED.rglob("*.*"))
    check(read(CACHE/"sensitivity_check.meta")["files"])
    check(read(CACHE/"pooled.meta")["files"])
    files+=list(CODE.glob("*.py"))+[CODE/"PLAN.md",CODE/"SIMILARITY.md",Path("intervals.py"),Path("blind/predictions.json")]
    files+=list(Path(s) for s in ("cohort_study.py","components.py","package/delta.py","items.py",
          "sample.py","student_space.py","tables_study.py","preload.py","main_candidates.jsonl",
          "blind/cases.json","blind/graph.json","fit/environment.json"))
    check(read("blind/predictions.json")["files"])
    for ref in CACHE.glob("*.json"):
        d=read(ref)
        assert d["sha256"]==digest(ref.with_suffix(".npz"))
        assert d["rows_hash"]==digest(DATA/(d["part"]+".json"))
        assert d["code"]==digest(CODE/"capture.py")
    fits=0
    for pool in cohorts():
        stamp=read(PRED/f"{pool}_weights.json")
        check(stamp["sources"])
        files.extend(Path(p) for p in stamp["sources"])
        assert stamp["sha256"]==digest(PRED/f"{pool}_weights.npz")
        for suffix in ("student","teacher","export"):
            check(read(PRED/f"{pool}_{suffix}.json")["files"])
        for name in ALL:
            scores=np.load(PRED/pool/(name+".npy"),mmap_mode="r",allow_pickle=False)
            assert scores.shape==(len(LEVELS),len(SEEDS),len(raw)) and np.isfinite(scores).all()
            fits+=len(LEVELS)*len(SEEDS)
        with np.load(PRED/f"{pool}_weights.npz") as z:
            assigned=list(z["seeds"])
            assert assigned==[i+(0 if pool=="existing" else 10000) for i in SEEDS]
            assert all(np.allclose(z[f"q_{b}"].sum(1),1) for b in LEVELS)
        assert list(RELEASE)==read(PRED/f"{pool}_export.json")["models"]
    return dict(files=bind(files),decision_vectors=fits,held=config["held"],methods=list(ALL),
                original=config["original"],plan=config["plan"],sampling=digest(DATA/"selection.json"))


def open_sealed():
    meta=read(LOCK)
    check(meta["files"])
    selection=check_key()
    assert meta["plan"]==selection["plan"] and meta["original"]==selection["original"]
    rows=read(DATA/"held.json")
    truth=np.asarray(read(DATA/"key.json"))
    assert len(truth)==len(rows)==meta["held"] and set(truth)=={0,1}
    return rows,domains(rows),truth.astype(bool)


if __name__=="__main__":
    proof=check_inputs()
    if LOCK.exists():
        assert proof==read(LOCK)
    else:
        save(LOCK,proof)
    print("Sealed",digest(LOCK),len(proof["files"]),proof["decision_vectors"],flush=True)
