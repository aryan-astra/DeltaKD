"""Independent application of the locked transfer recipe to whole-question label draws."""
import gc
import json
from pathlib import Path
import time
import sys

import numpy as np
import torch

from choice.data import ROOT, DATASETS, COUNT
from choice.view import direct, views, target_view, get, null, shift, unit
from components import read
from restore_study import fingerprint
from student_space import REPEATS, BUDGETS, tensor, index, solve, export_np
from transfer import Transfer, Recipe
from views import aligned, hypothesis

CONDITIONS = (
    Recipe("aligned", 2., .25, hidden=10.),
    Recipe("matched", 2., .25, scores=10.),
    Recipe("tuned_score", .5, 1.5, scores=10.),
    Recipe("gold", .5), Recipe("prior", 2., .25),
    Recipe("student_features", 2., .25, hidden=10.),
    Recipe("null0", 2., .25, hidden=10., shuffle=3301),
    Recipe("null1", 2., .25, hidden=10., shuffle=7601),
    Recipe("null2", 2., .25, hidden=10., shuffle=12101),
)


def samples(k):
    perm = np.stack([np.random.default_rng(s).permutation(COUNT) for s in REPEATS])
    return {b: index((perm[:, :b, None]*k + np.arange(k)).reshape(len(perm), -1))
            for b in BUDGETS}, perm


def predict_linear(a, w, k):
    n, _ = a.shape
    return export_np((a @ w).T.reshape(len(BUDGETS), len(REPEATS), n//k, k))


def refs(g, role, train, valid):
    a, b, mu = direct(valid, train["logits"].mean(0))
    z = valid["logits"]
    loc = ROOT / "scores" / f"{g}_{role}.npz"
    np.savez(loc, raw=export_np(z[:, 0]), raw_second=export_np(shift(z[:, 1])),
             centered=export_np(a), centered_second=export_np(b), mean=export_np(mu))


def question_fit(g, depth):
    begin = time.monotonic()
    k = DATASETS[g][2]
    tags = [f"{g}_{s}" for s in ("train", "validation")]
    observed = read(ROOT / "release.json")["files"]
    train_keys = ROOT / f"{g}_train_key.json"
    for p in [train_keys, *(ROOT / (s+".json") for s in tags)]:
        assert fingerprint(p) == observed[str(p)]
    y = index(read(train_keys))
    assert len(y) == COUNT and int(y.max()) < k
    target = (torch.nn.functional.one_hot(y, k).double()*k - 1)/np.sqrt(k-1)
    assert torch.allclose(target.mean(1), torch.zeros_like(target[:, 0]))
    draw, order = samples(k)
    tr, va = [get("student", g, split) for split in ["train", "validation"]]
    tutor = get("teacher", g, "train")
    if depth == 20:
        refs(g, "student", tr, va)
        refs(g, "teacher", tutor, get("teacher", g, "validation"))
    taps = [0, 1] if depth == 20 else [0, 1, 2, 3]
    (x, x2, v, v2), params, diagnostics = views("student", g, taps, tr, va)
    m, d = (x + x2)/2, (x - x2)/2
    j = hypothesis(m, d, .05)
    del d, x2
    p, scores, nu, sorting = target_view(tutor)
    base = j @ p[:, None]
    bs = aligned(m, j, scores)
    (a, b), _, err = views("teacher", g, [1, 2, 3], tutor)
    teacher = unit((a+b)/2)
    del a, b, tutor
    (a, b), _, se = views("student", g, [1, 2, 3], tr)
    own = unit((a+b)/2)
    del a, b, tr, va
    diag = dict(teacher_err=err, student_err=diagnostics+se, depth=depth, columns=int(nu.shape[1]))
    weights = {key: export_np(val) for key, val in params.items()}
    weights["draw_order"] = order
    diag["stationarity"] = {}
    for r in CONDITIONS:
        xa = x
        if r.scores:
            xa = (x + r.scores*(x @ bs) @ bs.T)/(1+r.scores)
        if r.hidden:
            h = own if r.method == "student_features" else teacher
            if r.shuffle:
                h = null(teacher, nu, sorting, r.shuffle)
            feat = aligned(m, j, h)
            xa = (x + r.hidden*(x @ feat) @ feat.T)/(1+r.hidden)
            del feat, h
        # Same normal equations as the main fitted head, now indexing whole questions.
        prior = base*r.prior
        ws, errors = [], []
        for budget, ids in draw.items():
            for idx in ids.split(2 if k*budget <= 1024 else 1):
                a, q = x[idx], xa[idx]
                known = target.flatten()[idx, None]
                alpha = solve(a @ q.mT, known - a @ prior, r.lam)
                w = prior + q.mT @ alpha
                grad = r.lam*(w-prior) + q.mT @ (a @ w-known)
                errors.append(float(grad.abs().max()))
                ws.append(w.squeeze(-1))
            del a, q
        weights_all = torch.cat(ws, dim=0).T
        assert max(errors) < 1e-7 and torch.isfinite(weights_all).all()
        diag["stationarity"][r.method] = max(errors)
        weights[r.method] = export_np(weights_all)
        loc = ROOT / "scores" / f"{g}_{depth}_{r.method}.npz"
        np.savez(loc, original=predict_linear(v, weights_all, k),
                 rotated=predict_linear(v2, weights_all, k))
        print(g, depth, r.method, round(time.monotonic()-begin, 1), flush=True)
        del xa
    stem = ROOT / "weights" / f"{g}_{depth}"
    np.savez(stem.with_suffix(".npz"), **weights)
    diag["seconds"] = time.monotonic()-begin
    diag["params_sha256"] = fingerprint(stem.with_suffix(".npz"))
    stem.with_suffix(".json").write_text(json.dumps(diag, sort_keys=True, indent=2))


def main():
    for depth in (20, 28):
        for g in DATASETS:
            dest = ROOT / "weights" / f"{g}_{depth}.json"
            if dest.exists():
                assert fingerprint(dest.with_suffix(".npz")) == read(dest)["params_sha256"]
                continue
            question_fit(g, depth)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
