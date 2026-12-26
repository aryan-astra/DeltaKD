"""Paired timing summaries. Vary matched groups of prompts and complete repeated rounds."""
import numpy as np
import pandas as pd

from registry import DIR, read
from restore_study import fingerprint

B = 20000
SEED = 908221


def estimate():
    raw = pd.read_csv("out/latency.csv")
    meta = read("out/latency.json")
    assert fingerprint("out/latency.csv") == meta["raw_sha256"]
    assert len(raw)==864 and raw.ms.min()>0
    rows = []
    rng = np.random.default_rng(SEED)
    members = ("delta20", "ordered25", "ordered28")
    result = {}
    for size in (1, 32):
        frame = raw[raw.batch==size]
        paired = frame.groupby(["round", "stratum"])
        assert paired.position.nunique().eq(3).all() and paired["head"].nunique().eq(3).all()
        assert paired.padded.nunique().eq(1).all() and paired.tokens.nunique().eq(1).all()
        table = frame.pivot(index=["round", "stratum"], columns="head", values="ms")[list(members)]
        assert table.notna().all(axis=None) and len(table)==6*24
        times = table.to_numpy().reshape(6, 24, 3)
        ri = rng.integers(0, 6, size=(B, 6, 1))
        si = rng.integers(0, 24, size=(B, 1, 24))
        # Ratio of paired arithmetic means with all heads seeing identical resamples.
        time = times.mean((0, 1))
        dev = times[ri, si].mean((1, 2))
        speed = dev[:, 2:3]/dev
        result[f"ms_{size}"] = dev
        result[f"speed_{size}"] = speed
        for j, name in enumerate(members):
            spec = meta["models"][name]
            m = next(m for m in meta["timing"] if m["model"]==name and m["batch"]==size)
            assert np.isclose(m["mean_ms"], time[j]) and np.isclose(m["speedup"], time[2]/time[j])
            lo, hi = np.quantile(speed[:, j], [.025, .975])
            ml, mh = np.quantile(dev[:, j], [.025, .975])
            assert np.isclose(m["pairs_per_second"], 1000*size/time[j])
            rows.append(dict(**m, p025_ms=ml, p975_ms=mh, p025_speed=lo, p975_speed=hi,
                       ms_saved=time[2]-time[j], latency_reduction=1.-time[j]/time[2],
                       backbone_parameters=spec["params"], head_file_bytes=spec["head_bytes"],
                       backbone_mib=spec["weight_bytes"]/2**20,
                       peak_forward_mib=frame.loc[frame["head"]==name, "active_plus_mib"].max()))
    df = pd.DataFrame(rows)
    df.to_csv(DIR/"latency_summary.csv", index=False)
    np.savez(DIR/"latency_draws.npz", **result, models=members, seed=SEED)
    print(df[["batch", "model", "mean_ms", "p50_ms", "speedup", "p025_speed", "p975_speed"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    estimate()
