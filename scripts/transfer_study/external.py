"""Descriptive cluster intervals on unfamiliar sources and fixed-threshold error tradeoffs."""
import numpy as np
import pandas as pd

from metrics_study import open_exam
from registry import DIR, N, MAIN, OTHER, read

SEED = 1776001
B = 20000
MODELS = (
    "low/aligned/64", "low/score/64", "low/score_matched/64", "low/gold/64", "low/gold20/256",
    "low/gold28/256", "low/reverse/64", "low/self_only/64", "low/aligned/256", "low/large_aligned/64",
    "full/ordered25", "full/ordered28", "full/ordered20", "full/one_order", "full/ordinary",
    "full/teacher_aligned", "full/teacher_score", "adapter/labels/direct", "adapter/features/direct",
    "adapter/scores/direct", "adapter/shuffle/direct", "ref/student", "ref/teacher", "ref/large",
    "ref/nli", "ref/teacher_calibrated", "ref/large_calibrated", "live/delta20", "live/ordered25"
)
PAIRS = (
    ("low/aligned/64", "low/score/64"), ("low/aligned/64", "low/score_matched/64"),
    ("low/aligned/64", "low/gold/64"), ("low/aligned/64", "low/gold20/256"),
    ("low/aligned/64", "low/gold28/256"), ("low/aligned/64", "low/reverse/64"),
    ("low/aligned/64", "ref/teacher"), ("low/aligned/64", "ref/large"),
    ("low/aligned/64", "ref/student"), ("low/aligned/64", "ref/nli"),
    ("full/ordered25", "full/ordered28"), ("full/ordered25", "full/one_order"),
    ("full/ordered25", "full/ordinary"), ("full/ordered25", "ref/teacher"),
    ("full/ordered25", "ref/large"), ("full/ordered25", "ref/nli"),
    ("full/teacher_aligned", "full/teacher_score"), ("low/large_aligned/64", "low/aligned/64"),
    ("adapter/features/direct", "adapter/scores/direct"),
    ("adapter/features/direct", "adapter/shuffle/direct"),
    ("live/delta20", "ref/teacher"), ("live/ordered25", "ref/large")
)


def cluster_values(ix, y, group, correct, rng, reps=B):
    _, pos = np.unique(group[ix], return_inverse=True)
    c = pos.max()+1
    bins = np.zeros((c, 2, correct.shape[1]+1))
    for label in (0, 1):
        sub = y[ix] == bool(label)
        np.add.at(bins[:, label, :-1], pos[sub], correct[ix[sub]])
        np.add.at(bins[:, label, -1], pos[sub], 1.)
    def ba(count):
        return 50.*(count[:, :, :-1] / count[:, :, -1:]).sum(axis=1)
    total = ba(bins.sum(axis=0, keepdims=True))[0]
    out = np.empty((reps, len(total)))
    invalid = 0
    row = 0
    while row < reps:
        n = min(reps-row, 256)
        indices = rng.integers(0, c, size=(n, c))
        counts = np.zeros((n, c))
        np.add.at(counts, (np.arange(n)[:, None], indices), 1.)
        counts = (counts @ bins.reshape(c, -1)).reshape(n, 2, -1)
        valid = (counts[:, :, -1]>0).all(axis=1)
        invalid += int((~valid).sum())
        assert invalid < reps
        out[row:row+valid.sum()] = ba(counts[valid])
        row += valid.sum()
    return total, out, int(c), invalid


def external(rows, y):
    rng = np.random.default_rng(SEED)
    meta = read("blind/panel.json")
    with np.load(DIR/"correct.npz") as f:
        correct = np.column_stack([np.unpackbits(f[m], axis=1, count=N).mean(0) for m in MODELS])
    metrics = pd.read_csv(DIR/"metrics.csv").set_index(["model", "subset"])
    groups = rows.cluster.to_numpy()
    full, by_model, comparisons = {}, [], []
    for name in OTHER:
        ix = np.flatnonzero(rows.domain.to_numpy()==name)
        val, boot, n, skipped = cluster_values(ix, y, groups, correct, rng)
        assert n == meta["clusters"][name]
        assert np.allclose(val, [metrics.at[(m, name), "balanced"]*100 for m in MODELS], atol=1e-9)
        full[name] = val, boot, n, skipped
    full["outside"] = tuple(np.mean([v[i] for v in full.values()], axis=0) for i in range(2)) + (
                        sum(v[2] for v in full.values()), sum(v[3] for v in full.values()))
    for g, (val, boot, n, skipped) in full.items():
        for j, name in enumerate(MODELS):
            lo, hi = np.quantile(boot[:, j], [.025, .975])
            by_model.append(dict(model=name, subset=g, balanced=val[j], low=lo, high=hi,
                                 clusters=n, discarded=skipped))
        for left, right in PAIRS:
            a, b = MODELS.index(left), MODELS.index(right)
            lo, hi = np.quantile(boot[:, a]-boot[:, b], [.025, .975])
            comparisons.append(dict(left=left, right=right, subset=g, difference=val[a]-val[b],
                                    low=lo, high=hi, clusters=n, discarded=skipped))
    pd.DataFrame(by_model).to_csv(DIR/"outside.csv", index=False)
    pd.DataFrame(comparisons).to_csv(DIR/"outside_effects.csv", index=False)
    np.savez(DIR/"outside_draws.npz", models=np.array(MODELS), seed=SEED,
             **{k: v[1] for k, v in full.items()})


def errors():
    data = pd.read_csv(DIR/"metrics.csv").set_index(["model", "subset"])
    rows = []
    # Per-draw means. Entries may be fractional. Cost compares two fixed binary policies,
    # unit cost per miss, multiple cost per false accept, no tuning or recalibration.
    for group in ("main", "public_origin", "paws_public", "paws_unused", *MAIN, *OTHER):
        for left, right in PAIRS:
            a, b = data.loc[(left, group), :], data.loc[(right, group), :]
            tp = a.tp - b.tp
            fp = a.fp - b.fp
            assert np.isclose(tp, b.fn - a.fn) and np.isclose(fp, b.tn - a.tn)
            ratio = tp/fp if abs(fp)>1e-12 and tp/fp>0 else np.nan
            rows.append(dict(subset=group, left=left, right=right, n=a.n,
                    extra_matches=tp, extra_false_accepts=fp, break_even=ratio,
                    **{f"avoided_per_1k_at_{k:g}": (tp-k*fp)*1000/a.n for k in (.5, 1, 2, 3, 5)}))
    pd.DataFrame(rows).to_csv(DIR/"costs.csv", index=False)


if __name__ == "__main__":
    external(*open_exam())
    errors()
    print("Checked external class recalls and paired cluster intervals", len(PAIRS), B)
