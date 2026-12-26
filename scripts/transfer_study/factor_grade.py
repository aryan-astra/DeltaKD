"""Describe controlled source replacements with common labels and prompts."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from factor_fit import OUT, ROLES, ORIGINAL
from registry import MAIN, OTHER, N, DIR, HEADS, LOCK, read
from restore_study import fingerprint
from student_space import BUDGETS, REPEATS
from metrics_study import open_exam
from intervals import sample

SEED = 654726


def files():
    manifest = read(OUT / "index.json")
    assert manifest["plan"] == fingerprint("SOURCES.md")
    locked = read(LOCK)["files"]
    for s in ROLES:
        for h in ROLES:
            m = manifest["cells"][s+"_"+h]
            if "prediction" in m:
                p = Path(m["prediction"])
                assert fingerprint(p)==m["sha256"]==locked[str(p)]
                assert fingerprint(m["file"])==m["hash"]==locked[m["file"]]
            else:
                assert s==h and s in ORIGINAL
                assert fingerprint(m["original"])==m["hash"]==locked[m["original"]]
                p = HEADS / "low" / (ORIGINAL[s]+".npz")
                assert fingerprint(p) == locked[str(p)]
            with np.load(p) as z:
                value = z["panel"]
                assert value.shape==(3, 32, N) and np.isfinite(value).all()
                yield s, h, value


def effects(m):
    result = {}
    for a, b in combinations(ROLES, 2):
        # First index determines the prior, second determines the covariance.
        d0, d1 = m[a, b]-m[a, a], m[b, b]-m[b, a]
        p0, p1 = m[b, a]-m[a, a], m[b, b]-m[a, b]
        terms = dict(joint=m[b, b]-m[a, a], hidden_at_low=d0, hidden_at_high=d1,
                     prior_at_low=p0, prior_at_high=p1, mean_hidden=(d0+d1)/2,
                     mean_prior=(p0+p1)/2, interaction=d1-d0)
        assert np.allclose(terms["joint"], terms["mean_hidden"]+terms["mean_prior"])
        assert np.allclose(terms["interaction"], p1-p0)
        for name, v in terms.items():
            result[(a, b, name)] = v
    return result


def run():
    rows, y = open_exam()
    dom = rows.domain.to_numpy()
    main = np.flatnonzero(np.isin(dom, MAIN))
    blocks = [np.flatnonzero((dom==d) & (y==k)) for d in MAIN for k in (False, True)]
    assert [len(k) for k in blocks] == [2048]*6
    matrix, fits = {}, []
    for a, b, z in files():
        corr = ((z>0) == y[None, None]).astype("f")
        matrix[a, b] = corr
        rates = dict(main=corr[:, :, main].mean(-1)*100.)
        for d in (*MAIN, *OTHER):
            rates[d] = corr[:, :, dom==d].mean(-1)*100.
            rates[d+"_balanced"] = sum(50.*corr[:, :, (dom==d) & (y==k)].mean(-1)
                                        for k in (False, True))
        for j, budget in enumerate(BUDGETS):
            for i, seed in enumerate(REPEATS):
                fits.append(dict(prior=a, hidden=b, budget=budget, seed=seed,
                                  **{k: float(v[j, i]) for k, v in rates.items()}))
    t = pd.DataFrame(fits)
    t.to_csv(DIR / "source_fits.csv", index=False)
    assert len(t) == 864
    by = t.drop(columns="seed").groupby(["prior", "hidden", "budget"]).mean()
    by.to_csv(DIR / "source_cells.csv")
    macro = by.groupby(["prior", "hidden"]).mean()
    macro.to_csv(DIR / "source_matrix.csv")
    outputs, keys, fixeds, crosseds = [], [], [], []
    for j, budget in enumerate(["all", *BUDGETS]):
        m = {k: (v.mean(0, dtype="d") if j == 0 else v[j-1].astype("d")) for k, v in matrix.items()}
        comp = effects(m)
        # Common generator seeds keep exactly the same blocks and draw weights.
        fixed, crossed = sample(list(comp.values()), blocks, reps=20000, seed=SEED)
        fixeds.append(fixed)
        crosseds.append(crossed)
        for i, ((a, b, name), v) in enumerate(comp.items()):
            keys.append(f"{budget}/{a}/{b}/{name}")
            z = v[:, main].mean(-1)*100.
            fl, fh = np.quantile(fixed[:, i], [.025, .975])
            cl, ch = np.quantile(crossed[:, i], [.025, .975])
            outputs.append(dict(low=a, high=b, intervention=name, budget=budget,
                                difference=z.mean(), fixed_lo=fl, fixed_hi=fh,
                                crossed_lo=cl, crossed_hi=ch, wins=int((z>0).sum()),
                                **{d: 100*v[:, dom==d].mean() for d in MAIN}))
        del m, comp
    for parts in (fixeds, crosseds):
        assert np.allclose(parts[0], np.mean(parts[1:], axis=0))
    np.savez(DIR / "source_resamples.npz", seed=SEED, fixed=np.hstack(fixeds),
             crossed=np.hstack(crosseds), names=keys)
    table = pd.DataFrame(outputs)
    table.to_csv(DIR / "source_effects.csv", index=False)
    print(macro.main.unstack().round(4).to_string())
    print(table[(table.budget=="all") & (table.low=="own") & (table.high=="teacher")].round(4).to_string())


if __name__ == "__main__":
    run()
