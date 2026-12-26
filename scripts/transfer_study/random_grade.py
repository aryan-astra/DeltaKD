"""Paired label-blind robustness checks. No changes to the main estimands."""
import numpy as np
import pandas as pd

from metrics_study import open_exam, columns
from student_space import REPEATS, labels, groups
from registry import MAIN, OTHER, N, DIR, read, LOCK
from random_labels import select, ROOT, OUT
from restore_study import fingerprint
from intervals import sample


def main():
    rows, y = open_exam()
    dom = rows.domain.to_numpy()
    blocks = [np.where((dom==d) & (y==k))[0] for d in MAIN for k in (False, True)]
    ix = np.concatenate(blocks)
    proof = read(LOCK)["files"]
    for p, h in read(OUT / "index.json").items():
        assert h==fingerprint(p)
        if p!="SAMPLING.md":
            assert proof[p]==h
    counts = []
    g = groups("train")
    t = labels("train")
    with np.load(ROOT / "indices.npz") as f:
        for n, draws in select(g).items():
            assert np.array_equal(f[str(n)], draws)
            for seed, draw in zip(REPEATS, draws, strict=True):
                assert len(draw)==len(np.unique(draw))==3*n
                for j, source in enumerate(MAIN):
                    target = t[draw[g[draw]==j]]
                    assert len(target)==n
                    counts.append(dict(source=source, size=n, seed=seed, positives=int((target>0).sum())))
    pd.DataFrame(counts).to_csv(DIR/"random_counts.csv", index=False)
    values = {}
    records = []
    for p in sorted(OUT.glob("*.npz")):
        with np.load(p) as f:
            score = f["margin"]
        assert score.shape==(1 if p.stem=="surface1536" else len(REPEATS), N)
        assert np.isfinite(score).all()
        values[p.stem] = ((score>0)==y[None]).astype("d")
        for group in ("main", *MAIN, *OTHER):
            ids = ix if group=="main" else np.flatnonzero(dom==group)
            stats = columns(score[:, ids], y[ids], None)
            for i in range(len(score)):
                records.append(dict(model=p.stem, fit=i, source=group,
                                    **{k: v[i] for k, v in stats.items()}))
    per = pd.DataFrame(records)
    per.to_csv(DIR/"random_per_fit.csv", index=False)
    by = per.drop(columns="fit").groupby(["model", "source"]).mean()
    by.to_csv(DIR/"random_metrics.csv")
    contrasts = {k: values["aligned"]-v for k, v in values.items() if k!="aligned"}
    fixed, crossed = sample(list(contrasts.values()), blocks, reps=20000, seed=81878)
    table = []
    for j, (name, data) in enumerate(contrasts.items()):
        a, b = np.quantile(fixed[:, j], [.025, .975])
        c, d = np.quantile(crossed[:, j], [.025, .975])
        delta = 100*data[:, ix].mean(axis=1)
        table.append(dict(left="aligned", right=name,
                          difference=delta.mean(), fixed_lo=a, fixed_hi=b, crossed_lo=c, crossed_hi=d,
                          wins=int((delta>0).sum()), **{g:100*data[:, dom==g].mean() for g in MAIN}))
    pd.DataFrame(table).to_csv(DIR/"random_effects.csv", index=False)
    np.savez(DIR/"random_draws.npz", keys=np.array(list(contrasts)), seed=81878,
             fixed=fixed, crossed=crossed)
    print(by.xs("main", level=1)[["accuracy","yes_recall","no_recall"]].round(4).to_string())
    print(pd.DataFrame(table).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
