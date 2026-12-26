"""Cross the origins of the score prior and hidden covariance. No new development choices."""
from pathlib import Path
import json
import time

import numpy as np
import torch

from components import read
from score_study import folded, coefficients, panel
from restore_study import fingerprint
from student_space import (BUDGETS, REPEATS, arrays, draws, export_np, cache, groups)
from transfer import Transfer, Recipe
from views import signals, aligned, vectors

ROLES = ("own", "teacher", "large")
ROOT = Path("fit/source_swap")
OUT = Path("out/source_swap")
ORIGINAL = {"teacher": "aligned", "large": "large_aligned"}


def make():
    start = time.monotonic()
    for folder in (ROOT, OUT):
        folder.mkdir(exist_ok=True)
    assert fingerprint("out/train_own.npz") == read("out/train_own.json")["sha256"]
    ids = draws(REPEATS)
    with np.load("fit/draws.npz") as prev:
        assert all(np.array_equal(export_np(x), prev[str(k)]) for k, x in ids.items())
    data = arrays()
    t = Transfer(data, 20, "teacher", .05, "both")
    config = Recipe("aligned", 2., .25, hidden=10., kind="stack", residual=False)
    z = t.scale
    diagnostics = {}
    for hidden in ROLES:
        v = vectors(hidden, "stack", strip=False)
        b = aligned(t.m, t.j, v)
        xa = (t.x + config.hidden * (t.x @ b) @ b.T)/(1.+config.hidden)
        del b, v
        for score in ROLES:
            name = score+"_"+hidden
            t.base = t.j @ signals(score)[0][:, None]
            w = torch.cat([t.fit(config, sub, xa) for draw in ids.values() for sub in draw.split(2)], dim=1)
            assert torch.isfinite(w).all()
            # Check that the already selected teacher and large-teacher diagonals are identical.
            if score==hidden and score in ORIGINAL:
                p = Path("fit/low") / (ORIGINAL[score]+".npz")
                with np.load(p) as f:
                    delta = abs(export_np(w) - f["w"]).max()
                assert delta < 1e-8
                diagnostics[name] = dict(original=str(p), error=float(delta), hash=fingerprint(p))
            else:
                path = ROOT / (name+".npz")
                np.savez(path, w=export_np(w), mode=z.mode, center=export_np(z.center[:, :z.size]),
                         scale=export_np(z.scale[:, :z.size]), dev=export_np(t.dev @ w))
                diagnostics[name] = dict(file=str(path), hash=fingerprint(path))
            print(name, diagnostics[name], round(time.monotonic()-start, 1), flush=True)
        del xa
    return diagnostics


def predict(info):
    raw = cache("panel", "out").astype("d").reshape(len(panel()), -1)
    val = cache("dev").astype("d").reshape(len(groups("dev")), -1)
    g = panel()
    for name, meta in info.items():
        if "file" not in meta:
            continue
        path = Path(meta["file"])
        assert fingerprint(path) == meta["hash"]
        with np.load(path) as f:
            w, b = coefficients(f)
            err = abs(folded(val, w, b, groups("dev")) - f["dev"]).max()
            assert err < 1e-8
        scores = folded(raw, w, b, g).T.reshape(len(BUDGETS), len(REPEATS), len(g))
        output = OUT / (name+".npz")
        np.savez(output, panel=scores)
        meta.update(prediction=str(output), sha256=fingerprint(output), dev_fold_err=float(err))
    assert len(info) == 9 and sum("prediction" in d for d in info.values()) == 7
    with (OUT / "index.json").open("x") as f:
        json.dump(dict(cells=info, plan=fingerprint("SOURCES.md")), f, indent=2, sort_keys=True)


if __name__ == "__main__":
    predict(make())
