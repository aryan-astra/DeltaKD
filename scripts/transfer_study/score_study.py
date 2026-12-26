"""Blind scoring and portable coefficient folding. No scoring function accepts a panel label."""
from pathlib import Path
import json
import time
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from student_space import MAIN, BUDGETS, REPEATS, labels, groups, cache
from restore_study import fingerprint

ROOT = Path("out/answers")
TRAIN = Path("fit")
N = 17806


def decode(p):
    return json.loads(Path(p).read_text())


def panel():
    path = Path("blind/cases.json")
    assert fingerprint(path) == decode("blind/panel.json")["files"][str(path)]
    rows = decode(path)
    assert len(rows) == N and all("y" not in r for r in rows)
    return np.array([MAIN.index(r["domain"]) if r["domain"] in MAIN else 3 for r in rows])


def coefficients(params):
    center, scale = params["center"], params["scale"]
    ids = [0, 1, 2, 3] if str(params["mode"]) == "group" else [3]*4
    n = center.shape[1]
    vector = params["w"].reshape(n, 1024, -1)
    w = vector[None, :, :, :] / scale[ids, :, :, None]
    b = -(center[ids, :, :, None]*w).sum(axis=(1, 2))
    return w.reshape(4, n*1024, -1), b


def folded(x, coef, bias, domains):
    out = np.empty((len(x), bias.shape[1]), dtype="d")
    for g in range(4):
        ix = np.flatnonzero(domains == g)
        if len(ix):
            out[ix] = x[ix, :coef.shape[1]] @ coef[g] + bias[g]
    assert np.isfinite(out).all()
    return out


def score():
    start = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=True)
    dom = panel()
    raw = {}
    for k in ("panel", "inverted"):
        assert fingerprint(f"out/{k}_student.npz") == decode(f"out/{k}_prefix.json")["student"]
        raw[k] = cache(k, "out").astype("d").reshape(N, -1)
    dev = cache("dev").astype("d").reshape(len(groups("dev")), -1)
    files = {}
    errors = {}
    for test in ("full", "low"):
        folder = ROOT / test
        folder.mkdir(exist_ok=True)
        for file, h in decode(TRAIN / f"{test}.json")["models"].items():
            p = TRAIN / test / file
            assert fingerprint(p) == h
            with np.load(p) as params:
                w, b = coefficients(params)
                check = folded(dev, w, b, groups("dev"))
                err = float(abs(check - params["dev"]).max())
                assert err < 1e-8
                errors[test+"/"+file] = err
            shape = (1, N) if test == "full" else (len(BUDGETS), len(REPEATS), N)
            data = {k: folded(x, w, b, dom).T.reshape(shape) for k, x in raw.items()}
            dest = folder / file
            np.savez(dest, **data)
            files[str(dest)] = fingerprint(dest)
            print(test, file, round(time.monotonic()-start, 2), flush=True)
    (ROOT / "linear.json").write_text(json.dumps(dict(files=files, errors=errors), sort_keys=True))


def intercepts(x, g):
    return np.stack([x[g == k].mean(axis=0) for k in range(3)] + [x.mean(axis=0)])


def logits(p):
    with np.load(p) as f:
        l = f["logits"].astype("d")
    return l[:, :, 1] - l[:, :, 0]


def compare():
    dom = panel()
    g = groups("train")
    y = labels("train")
    result = {}
    readout = np.load(TRAIN / "lm_head.npy").astype("d")
    a = cache("train")[:, -1].astype("d") @ readout
    b = cache("panel", "out")[:, -1].astype("d") @ readout
    result.update(student=b - intercepts(a, g)[dom], student_raw=b)
    coefs = {}
    for role in ["teacher", "large"]:
        train = Path("run" if role == "teacher" else "out") / f"train_{role}.npz"
        dest = Path(f"out/panel_{role}.npz")
        assert fingerprint(dest) == decode(dest.with_suffix(".json"))["sha256"]
        t, raw = logits(train), logits(dest)
        z = raw - intercepts(t, g)[dom]
        result[role] = z[:, 0] - z[:, 1]
        result[role+"_one"] = z[:, 0]
        result[role+"_raw"] = raw[:, 0] - raw[:, 1]
        reg = np.empty((4, 3))
        for k in range(4):
            ix = (g == k) if k < 3 else np.ones_like(g, dtype=bool)
            mean, std = t[ix].mean(0), t[ix].std(0)
            mdl = LogisticRegression(C=1., tol=1e-10, max_iter=1000).fit((t[ix]-mean)/std, y[ix])
            reg[k, :2] = mdl.coef_[0]/std
            reg[k, 2] = mdl.intercept_[0] - reg[k, :2] @ mean
        coefs[role] = reg
        result[role+"_calibrated"] = (raw*reg[dom, :2]).sum(1) + reg[dom, 2]
    result["nli"] = np.load("out/panel_nli_decision.npy")
    assert all(x.shape == (N,) and np.isfinite(x).all() for x in result.values())
    np.savez(TRAIN / "calibration.npz", **coefs)
    np.savez(ROOT / "references.npz", **result)
    print("Reference scores", len(result), fingerprint(ROOT / "references.npz"))


if __name__ == "__main__":
    {"linear": score, "refs": compare}[sys.argv[1]]()
