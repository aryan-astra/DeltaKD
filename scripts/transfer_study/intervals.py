"""Paired, item-stratified bootstrap with a crossed training-draw sensitivity analysis."""
import json
import time

import numpy as np
import pandas as pd
import torch

from registry import DIR, MAIN, N
from metrics_study import open_exam
from contrasts_study import build

B = 20000
SEED = 1623381


def weights(n, nrep, gen, device):
    z = torch.randint(n, (nrep, n), generator=gen, device=device)
    count = torch.zeros((nrep, n), dtype=torch.float64, device=device)
    return count.scatter_add_(1, z, torch.ones_like(count)) / n


def sample(items, blocks, reps=B, seed=SEED):
    """Inputs are one matrix [fits, items] per contrast. Use common draws everywhere."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed)
    size = [len(d) for d in items]
    columns = np.cumsum([0]+size)
    grouped = {r: np.flatnonzero(np.array(size) == r) for r in sorted(set(size))}
    locations = {r: torch.as_tensor(np.stack([np.arange(columns[j], columns[j+1]) for j in js]),
                                      device=device) for r, js in grouped.items()}
    # Every sample belongs to exactly one stratum. Each stratum receives weight 1/6.
    order = np.concatenate(blocks)
    assert len(np.unique(order)) == len(order)
    data = torch.as_tensor(np.vstack(items)[:, order].T.copy(), device=device, dtype=torch.float64)
    conditional = np.empty((reps, len(items)))
    crossed = np.empty_like(conditional)
    for lo in range(0, reps, 256):
        count = min(reps - lo, 256)
        w = torch.cat([weights(len(cell), count, gen, device) for cell in blocks], dim=1)/len(blocks)
        means = (w @ data)*100
        for r, js in grouped.items():
            perfit = means[:, locations[r]]
            fixed = perfit.mean(2)
            conditional[lo:lo+count, js] = fixed.cpu().numpy()
            varied = ((perfit * weights(r, count, gen, device)[:, None, :]).sum(2)
                      if r > 1 else fixed)
            crossed[lo:lo+count, js] = varied.cpu().numpy()
    return conditional, crossed


def run(rows, y):
    start = time.monotonic()
    blocks = [np.flatnonzero((rows.domain.to_numpy() == k) & (y == label))
              for k in MAIN for label in (False, True)]
    assert all(len(ix) == 2048 for ix in blocks)
    order = np.concatenate(blocks)
    with np.load(DIR / "correct.npz") as z:
        matrix = {k: np.unpackbits(z[k], axis=1, count=N).astype("d") for k in z.files}
    comp = build(matrix)
    names = list(comp)
    fixed, crossed = sample([d for _, d, _ in comp.values()], blocks)
    np.savez(DIR / "paired_draws.npz", keys=np.array(names), fixed=fixed, crossed=crossed,
             n=B, seed=SEED)
    table, details = [], []
    for j, (key, (family, d, bound)) in enumerate(comp.items()):
        assert (abs(d) <= 1.00000001).all()
        perfit = d[:, order].mean(1)*100
        means = float(perfit.mean())
        assert np.isclose(means, np.mean([d[:, ix].mean() for ix in blocks])*100)
        margin = .025 / 3
        limits = [margin, .025, .975, 1-margin]
        fa, fl, fh, fb = np.quantile(fixed[:, j], limits)
        ca, cl, ch, cb = np.quantile(crossed[:, j], limits)
        if len(perfit) == 1:
            assert np.array_equal(fixed[:, j], crossed[:, j])
        cutoff = min(fa, ca) if family == "practical" else min(fl, cl)
        row = dict(family=family, comparison=key, difference=means, fixed_lo=fl, fixed_hi=fh,
                   crossed_lo=cl, crossed_hi=ch, fixed_adj_lo=fa, fixed_adj_hi=fb,
                   crossed_adj_lo=ca, crossed_adj_hi=cb, n_fits=len(perfit), min_fit=perfit.min(),
                   max_fit=perfit.max(), sd=float(perfit.std(ddof=1)) if len(perfit)>1 else 0.,
                   wins=int((perfit>0).sum()), bound=bound, passed=bool(cutoff > bound),
                   **{k: float(100*d[:, rows.domain.to_numpy()==k].mean()) for k in MAIN})
        table.append(row)
        details.extend(dict(comparison=key, fit=j, difference=value) for j, value in enumerate(perfit))
    df = pd.DataFrame(table)
    df.to_csv(DIR / "paired.csv", index=False)
    pd.DataFrame(details).to_csv(DIR / "effects_per_fit.csv", index=False)
    main = df[df.family.isin(["primary", "specificity", "practical"])]
    main.to_csv(DIR / "primary.csv", index=False)
    flags = {family: bool(df.loc[df.family==family, "passed"].all()) for family in ("primary", "specificity")}
    flags["specificity"] &= flags["primary"]
    flags["cost_64_vs_256"] = bool(df.loc[df.comparison.str.startswith("aligned64 - gold") &
                                              (df.family=="practical"), "passed"].all())
    flags["early_exit"] = bool(df.set_index("comparison").at["ordered25 - ordered28","passed"])
    flags["adapter"] = bool(df.set_index("comparison").at["adapter features - scores","passed"])
    flags["seconds"] = time.monotonic()-start
    (DIR / "findings.json").write_text(json.dumps(flags, indent=2))
    print(main[["comparison", "difference", "fixed_lo", "fixed_hi", "crossed_lo", "crossed_hi",
                "crossed_adj_lo", "passed"]].round(4).to_string(index=False))
    print(flags)


if __name__ == "__main__":
    run(*open_exam())
