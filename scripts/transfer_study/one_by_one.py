"""Record true batch-one outputs for the fixed exported DeltaKD-20 head, without keys."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from package.delta import Delta
from registry import read, N, LOCK
from restore_study import fingerprint

LOC = Path("out/live")
DEST = LOC/"one_delta20.npz"
PART = LOC/"one_delta20.partial"


def run():
    if LOCK.exists():
        raise RuntimeError("Predictions are sealed")
    if DEST.with_suffix(".json").exists():
        assert fingerprint(DEST)==read(DEST.with_suffix(".json"))["sha256"]
        return
    torch.set_num_threads(1)
    start = time.monotonic()
    m = Delta("delta20", offline=True)
    origin = LOC/"delta20.npz"
    ref = read(origin.with_suffix(".json"))
    assert fingerprint(origin) == ref["sha256"]
    assert ref["head"]==fingerprint("package/delta20.npz") and ref["code"]==fingerprint("package/delta.py")
    assert fingerprint("blind/cases.json")==read("blind/panel.json")["files"]["blind/cases.json"]
    held = read("blind/cases.json")
    assert len(held)==N
    s = np.full(N, np.nan)
    with np.load(origin) as f:
        batched, sample = f["live"], f["subset"]
        s[sample] = f["solo"]
    # Redo only items that did not already have a single-input measurement.
    if PART.exists():
        with np.load(PART) as f:
            assert str(f["parent"]) == fingerprint(origin)
            assert np.array_equal(s[sample],f["s"][sample])
            s[:] = f["s"]
    todo = np.flatnonzero(~np.isfinite(s))
    for count, ix in enumerate(todo, start=1):
        r = held[ix]
        domain = r["domain"] if r["domain"] in ("qqp","paws","redis") else "other"
        s[ix] = m.predict(r["a"],r["b"],r["domain"] in ("qqp","mqp"),domain)["margin"]
        if count%1000==0:
            # Write to a temporary file first, so an interrupted run remains resumable.
            with PART.with_suffix(".tmp").open("wb") as fh:
                np.savez(fh, parent=fingerprint(origin), s=s)
            PART.with_suffix(".tmp").replace(PART)
            print(count, len(todo), round(time.monotonic()-start,2),flush=True)
    assert np.isfinite(s).all()
    np.savez(DEST, margin=s, from_original=sample)
    switches = np.flatnonzero((s>0)!=(batched>0))
    info = dict(sha256=fingerprint(DEST), parent=fingerprint(origin), total=N, inherited=len(sample),
          changes=len(switches), seconds=time.monotonic()-start, p99_abs=float(np.quantile(abs(s-batched),.99)),
          worst_abs=float(np.max(abs(s-batched))), peak_mib=torch.cuda.max_memory_allocated()/2**20,
          code=fingerprint("one_by_one.py"), head=ref["head"])
    DEST.with_suffix(".json").write_text(json.dumps(info,indent=2,sort_keys=True))
    print(info,flush=True)
    PART.unlink(missing_ok=True)


if __name__=="__main__":
    run()
