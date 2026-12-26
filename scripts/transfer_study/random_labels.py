"""No-label sampling control. Fit only on selected indices, never rebalance or retune."""
from pathlib import Path
import json
import re
import time
from collections import Counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from components import read
from gold_search import gold
from restore_study import fingerprint
from score_study import coefficients, folded, panel
from student_space import (arrays, design, groups, labels, cache, tensor, export_np, index, REPEATS)
from transfer import Transfer, Recipe
from views import aligned
from score_basis import score_matrix

ROOT = Path("fit/unsorted")
OUT = Path("out/unsorted")
NEG = {"no", "not", "never", "nothing", "without", "neither", "none", "nor", "nobody"}
GOLD = {
    "one20": ("pool", 20, "original", .1, 64),
    "both20": ("pool", 20, "strong", .025, 64),
    "both20_big": ("pool", 20, "strong", .025, 256),
    "both28_big": ("group", 28, "strong", .1, 256)
}
TRANSFER = {
    "aligned": ("teacher", Recipe("aligned", 2., .25, hidden=10., kind="stack", residual=False)),
    "score": ("teacher", Recipe("score", .5, 1.5, scores=10.)),
    "matched": ("teacher", Recipe("matched", 2., .25, scores=10.)),
    "self": ("own", Recipe("aligned", 2., .25, hidden=10., kind="stack", residual=False))
}


def select(g):
    out = []
    for seed in REPEATS:
        rng = np.random.default_rng(seed)
        source = [rng.permutation(np.flatnonzero(g == source)) for source in range(3)]
        out.append(np.column_stack(source).ravel())
    perm = np.stack(out)
    assert np.array_equal(np.sort(perm, axis=1), np.tile(np.arange(len(g)), (len(REPEATS), 1)))
    return {b: perm[:, :3*b] for b in (64, 256)}


def overlap(a, b):
    left, right = Counter(a), Counter(b)
    u = sum((left & right).values())
    return u/max(len(a)+len(b)-u, 1), u/max(1, min(len(a), len(b)))


def surface(row):
    a, b = [re.findall(r"[\w]+(?:['’]\w+)?", row[k].casefold()) for k in ("a", "b")]
    # Longest common subsequence on tokens, symmetric even for repeated words.
    h = [0]*(len(b)+1)
    for v in a:
        t = [0]
        for i, w in enumerate(b):
            t.append(max(t[-1], h[i+1], h[i]+int(v==w)))
        h = t
    short, long = sorted([len(a), len(b)])
    lcs = h[-1]
    nums = [sorted(re.findall(r"\d+", " ".join(s))) for s in (a, b)]
    neg = [any(val in NEG or val.endswith(("n't", "n’t")) for val in s) for s in (a, b)]
    bigrams = [list(zip(seq, seq[1:])) for seq in (a, b)]
    return [short, long, long-short, short/max(1,long), *overlap(a,b), *overlap(*bigrams),
            lcs/max(1, long), lcs/max(1, short), nums[0] != nums[1], neg[0] != neg[1],
            bool(a and b and a[0]==b[0]), bool(a and b and a[-1]==b[-1])]


def lexical(y, choices):
    a, z = [np.array(list(map(surface, read(path))), dtype="d")
            for path in ("run/train.json", "blind/cases.json")]
    assert np.isfinite(a).all() and np.isfinite(z).all()
    for n, subset in [*choices.items(), (1536, np.arange(len(y))[None])]:
        ws, intercepts = [], []
        for ix in subset:
            x = StandardScaler().fit(a[ix])
            lr = LogisticRegression(C=1., max_iter=2000, tol=1e-8).fit(x.transform(a[ix]), y[ix])
            w = lr.coef_[0]/x.scale_
            b = lr.intercept_[0] - x.mean_ @ w
            assert np.allclose(a @ w + b, lr.decision_function(x.transform(a)))
            ws.append(w)
            intercepts.append(b)
        name = "surface"+str(n)+".npz"
        np.savez(ROOT / name, w=np.asarray(ws), b=np.asarray(intercepts))
        np.savez(OUT / name, margin=(z @ np.asarray(ws).T + intercepts).T)


def record(name, s, w):
    assert w.shape==(s.size*1024, len(REPEATS)) and torch.isfinite(w).all()
    np.savez(ROOT / (name+".npz"), w=export_np(w), center=export_np(s.center[:, :s.size]),
             scale=export_np(s.scale[:, :s.size]), mode=s.mode)
    print(name, flush=True)


def train(choices):
    x = arrays()
    y = tensor(labels("train"))
    for name, (mode, depth, order, lam, n) in GOLD.items():
        m, d, _, s = design(x, mode, depth, order)
        w = torch.cat([gold(m, d, y, v, lam, order) for v in index(choices[n]).split(2)], dim=1)
        record(name, s, w)
        del m, d, s, w
    for origin in ("teacher", "own"):
        t = Transfer(x, 20, origin, .05, "both")
        t.bs = aligned(t.m, t.j, score_matrix(origin, "balanced"))
        for name, (role, recipe) in TRANSFER.items():
            if role!=origin:
                continue
            matrix = t.covariance(recipe)
            w = torch.cat([t.fit(recipe, v, matrix) for v in index(choices[64]).split(4)], dim=1)
            record(name, t.scale, w)
            del w, matrix
        del t


def main():
    for d in (OUT, ROOT):
        d.mkdir(exist_ok=True)
    ix = select(groups("train"))
    np.savez(ROOT / "indices.npz", **{str(n): v for n, v in ix.items()})
    train(ix)
    g = panel()
    x = cache("panel", "out").astype("d").reshape(len(g), -1)
    for name in [*GOLD, *TRANSFER]:
        file = name+".npz"
        with np.load(ROOT / file) as f:
            w, b = coefficients(f)
            np.savez(OUT / file, margin=folded(x, w, b, g).T)
    lexical(labels("train"), ix)
    assert len(list(OUT.glob("*.npz")))==11
    ident = {str(p): fingerprint(p) for d in (OUT, ROOT) for p in d.glob("*.npz")}
    ident["SAMPLING.md"] = fingerprint("SAMPLING.md")
    with (OUT / "index.json").open("x") as f:
        json.dump(ident, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
