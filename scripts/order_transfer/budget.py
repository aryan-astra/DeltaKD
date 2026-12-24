"""Fixed, training-only comparisons with nested labeled subsets."""
import numpy as np
from signals import solve


def low_data(x, Y):
    # All arms see the same unlabeled feature pool and fit only one score vector.
    # Each seed permutes the examples once, so larger subsets contain smaller ones.
    reg, gamma = .15, 4.
    seeds = [17,42,73,101,432]
    sizes = [32,128,512,2048]
    keys = list(Y)
    fixed = solve(x,np.stack(list(Y.values()),-1),gamma,reg)
    weights = list(fixed.T)
    rows = []
    for seed in seeds:
        order=np.random.default_rng(seed).permutation(len(x))
        for n in sizes:
            ix = order[:n]
            weights.append(solve(x[ix],Y['labels'][ix],gamma,reg).ravel())
            keys.append(f'gold_{n}_{seed}')
            rows.append((seed,n))
    return np.array(keys), np.array(weights).T, np.array(rows)
