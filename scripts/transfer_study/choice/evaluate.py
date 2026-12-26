"""Open the sealed choice study once and evaluate first-order and rotation robustness."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from choice.data import ROOT, DATASETS
from choice.seal import LOCK, verify
from choice.fit import CONDITIONS
from components import read
from intervals import sample
from restore_study import fingerprint
from student_space import REPEATS, BUDGETS

DEST = ROOT / "summary"
SEED = 6681921
PRIMARY = ("matched", "tuned_score", "gold", "null")


def predictions(g):
    for role in ("student", "teacher"):
        with np.load(ROOT / "scores" / f"{g}_{role}.npz") as z:
            for method in ("raw", "centered"):
                yield f"{role}/{method}", z[method][None], z[method+"_second"][None]
    for depth in (20, 28):
        for recipe in CONDITIONS:
            with np.load(ROOT / "scores" / f"{g}_{depth}_{recipe.method}.npz") as z:
                a, b = z["original"], z["rotated"]
                for j, k in enumerate(BUDGETS):
                    yield f"{depth}/{recipe.method}/{k}", a[j], b[j]


def grade(g, rec, packed):
    key = np.array(read(ROOT / f"{g}_validation_key.json"))
    k = DATASETS[g][2]
    assert 0 <= key.min() <= key.max() < k
    out = {}
    for tag, first, second in predictions(g):
        # Resolve exact ties at the earliest *displayed* letter.
        assert first.shape == second.shape == (len(first), len(key), k)
        p = first.argmax(-1)
        q = (np.roll(second, -1, axis=-1).argmax(-1) + 1) % k
        r = (first+second).argmax(-1)
        a, b, c = p==key, q==key, r==key
        out[tag] = a.astype("d")
        out[tag+"/two"] = c.astype("d")
        packed[g+"/"+tag] = np.stack((p, q, r)).astype("u1")
        for i in range(len(p)):
            rec.append(dict(source=g, n=len(key), model=tag, fit=i, correct=int(a[i].sum()),
                accuracy=a[i].mean(), rotated=b[i].mean(), agreement=(p[i]==q[i]).mean(),
                both=(a[i] & b[i]).mean(), two_order=c[i].mean(),
                ties=((first[i]==first[i].max(-1, keepdims=True)).sum(-1)>1).sum()))
    return out, len(key)


def contrasts(matrix):
    out = {}
    def arm(method, depth, budget):
        if budget == "all":
            return sum(arm(method, depth, n) for n in BUDGETS)/len(BUDGETS)
        if method == "null":
            return sum(arm(f"null{i}", depth, budget) for i in range(3))/3
        if "/" in method:
            return matrix[method]
        return matrix[f"{depth}/{method}/{budget}"]
    for depth in (20, 28):
        for budget in ("all", *BUDGETS):
            ref = arm("aligned", depth, budget)
            for control in (*PRIMARY, "prior", "student_features", "student/raw", "teacher/raw",
                            "student/centered", "teacher/centered", "student/centered/two",
                            "teacher/centered/two"):
                out[(depth, budget, control)] = ref - arm(control, depth, budget)
    return out


def main():
    assert LOCK.exists() and all(fingerprint(p)==d for p, d in read(LOCK).items())
    verify()
    records, packed, groups, blocks, start = [], {}, [], [], 0
    for source in DATASETS:
        group, n = grade(source, records, packed)
        blocks.append(np.arange(start, start+n))
        start += n
        groups.append(group)
    assert start == 4009 and len(records) == 3*(4+2*9*3*32)
    np.savez_compressed(DEST / "predictions.npz", **packed)
    t = pd.DataFrame(records)
    t.to_csv(DEST / "per_fit.csv", index=False)
    avg = t.groupby(["source", "model"]).mean(numeric_only=True).drop(columns=["fit"])
    avg.to_csv(DEST / "source.csv")
    macro = avg.drop(columns=["correct", "n", "ties"]).groupby(level="model").mean()
    macro.to_csv(DEST / "macro.csv")
    mat = {k: np.concatenate([g[k] for g in groups], axis=1) for k in groups[0]}
    pairs = contrasts(mat)
    fixed, crossed = sample(list(pairs.values()), blocks, reps=20000, seed=SEED)
    info, per = [], []
    for i, ((depth, budget, control), v) in enumerate(pairs.items()):
        ind = [100.*v[:, ix].mean(1) for ix in blocks]
        delta = np.mean(ind, axis=0)
        fl, fh = np.quantile(fixed[:, i], [.025, .975])
        cl, ch = np.quantile(crossed[:, i], [.025, .975])
        primary = depth==20 and budget=="all" and control in PRIMARY
        row = dict(depth=depth, budget=budget, control=control, primary=primary)
        info.append(dict(**row, difference=delta.mean(), fixed_lo=fl, fixed_hi=fh,
                       crossed_lo=cl, crossed_hi=ch, positive=bool(min(fl, cl)>0),
                       wins=int((delta>0).sum()), sd=delta.std(ddof=1),
                       **{g: x.mean() for g, x in zip(DATASETS, ind, strict=True)}))
        per.extend(dict(**row, seed=s, difference=z) for s, z in zip(REPEATS, delta, strict=True))
    table = pd.DataFrame(info)
    table.to_csv(DEST / "contrasts.csv", index=False)
    pd.DataFrame(per).to_csv(DEST / "effects_per_fit.csv", index=False)
    np.savez(DEST / "draws.npz", fixed=fixed, crossed=crossed, seed=SEED,
             keys=np.array(["/".join(map(str, k)) for k in pairs]))
    main_rows = table[table.primary]
    assert len(main_rows)==4
    finding = dict(passed=bool(main_rows.positive.all()), counts=[len(x) for x in blocks],
                   pinned=fingerprint(LOCK), seed=SEED)
    (DEST / "findings.json").write_text(json.dumps(finding, indent=2))
    print(main_rows.to_string(index=False))
    print(macro.loc[["20/aligned/64", "20/aligned/256", "28/aligned/256", "student/raw",
                     "teacher/raw", "student/centered", "teacher/centered"]].to_string())
    print(finding)


if __name__ == "__main__":
    main()
