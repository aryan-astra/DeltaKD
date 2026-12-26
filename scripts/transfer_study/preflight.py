"""Synthetic fixtures and consistency checks with no held-out labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from contrasts_study import build
from intervals import sample
from metrics_study import columns, doublets
from registry import read, N, BUDGETS, LOCK, SEEDS, ARMS, HEADS
from score_study import coefficients
from restore_study import fingerprint


def fixtures():
    demo = pd.DataFrame(dict(anchor=np.repeat(np.arange(1512), 2), domain=["mqp"]*3024))
    keys = np.tile([0, 1], 1512).astype(bool)
    perfect = np.stack([2*keys.astype("d")-1, np.zeros(len(keys))])
    test = doublets(demo, keys, perfect, "test")
    assert test[0]["rank"] == test[0]["both"] == 1 and test[1]["rank"] == .5
    y = np.array([0, 1, 0, 1, 0, 1, 1], dtype=bool)
    mat = np.array([[-2., 1., 0., 0., -2., -.5, 1.], [0.]*7, [1.]*7])
    metrics = columns(mat, y, mat)
    for j, row in enumerate(mat):
        assert metrics["swap_change"][j] == 0
        score = row > 0
        for measure, value in [("accuracy", accuracy_score(y, score)), ("balanced", balanced_accuracy_score(y, score)),
                               ("auc", roc_auc_score(y, row)), ("f1", f1_score(y, score, zero_division=0))]:
            assert np.isclose(metrics[measure][j], value)
    # CPU-only smoke bootstrap while long frozen-panel inference is in progress.
    a = np.array([[1, 1, -1, -1], [1, 1, 1, 1]], dtype="d")
    b = np.array([[1, 1, 0, 0]], dtype="d")
    c, d = sample([a, -a, b], [np.arange(2), np.arange(2, 4)], 2560, 41298)
    assert np.all(c[:, 0] == 50) and np.all(c[:, 2] == 50)
    assert np.array_equal(d[:, 0], -d[:, 1]) and np.array_equal(d[:, 2], c[:, 2])
    assert set(d[:, 0]) == {0., 50., 100.}
    assert abs(np.mean(d[:, 0])-50) < 3
    print("Fixture confusion, ties, AUROC, F1, doublets and common resampling passed", flush=True)


def synthetic():
    values = {}
    for p in (HEADS / "low").glob("*.npz"):
        for b in BUDGETS:
            values[f"low/{p.stem}/{b}"] = np.ones((32, 9))
    for p in (HEADS / "full").glob("*.npz"):
        values[f"full/{p.stem}"] = np.ones((1, 9))
    for arm in ARMS + ("frozen",):
        for h in ("direct", "adj", "matched", "ordered"):
            values[f"adapter/{arm}/{h}"] = np.ones((1 if arm == "frozen" else 5, 9))
    for k in ["ref/teacher", "ref/large", "ref/teacher_calibrated", "ref/large_calibrated",
              "ref/student", "ref/nli", "live/ordered25", "live/delta20"]:
        values[k] = np.ones((1, 9))
    contrasts = build(values)
    assert all((m == 0).all() for _, m, _ in contrasts.values())
    assert sum(family == "primary" for family, *_ in contrasts.values()) == 5
    assert sum(family == "practical" for family, *_ in contrasts.values()) == 4
    print("Synthetic comparisons passed", len(contrasts), flush=True)


def preflight():
    error = {}
    for name, h in read("out/answers/linear.json")["files"].items():
        assert fingerprint(name) == h
    # Direct, unfused prediction versus exported heads on two orientations.
    raw = read("blind/cases.json")
    g = np.array([dict(qqp=0, paws=1, redis=2).get(r["domain"], 3) for r in raw])
    select = np.random.default_rng(99115).choice(len(raw), 128, replace=False)
    for view in ("panel", "inverted"):
        with np.load(f"out/{view}_student.npz") as f:
            x = f["states"][select].astype("d")
        errs = []
        for group in ["low", "full"]:
            for file in sorted(Path("fit", group).glob("*.npz")):
                with np.load(file) as z, np.load(HEADS / group / file.name) as scores:
                    k = z["center"].shape[1]
                    ix = g[select] if str(z["mode"])=="group" else np.full(len(select), 3)
                    independent = ((x[:, :k] - z["center"][ix]) / z["scale"][ix]).reshape(len(ix), -1)
                    delta = abs(independent @ z["w"] - scores[view].reshape(-1, N)[:, select].T)
                    assert np.max(delta) < 1e-8
                    errs.append(float(np.max(delta)))
        error[view] = max(errs)
    print("Direct prediction parity", error, flush=True)
    Path("fit/linear_audit.json").write_text(json.dumps(error, indent=2))


if __name__ == "__main__":
    fixtures()
    synthetic()
    preflight()
