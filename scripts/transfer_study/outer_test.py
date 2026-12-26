"""Sanity checks with a repeated text group and class-skewed predictions."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from external import cluster_values, MODELS, PAIRS


def test():
    assert len(MODELS)==len(set(MODELS))
    assert all(a in MODELS and b in MODELS for a,b in PAIRS)
    rng = np.random.default_rng(8169431)
    cluster = np.repeat(np.arange(51), rng.integers(1, 30, size=51))
    y = rng.random(len(cluster)) < .3
    p = np.column_stack([y, ~y, np.ones_like(y), rng.random(len(y)) < .25])
    ref = [100*balanced_accuracy_score(y, c) for c in p.T]
    val, z, groups, discarded = cluster_values(np.arange(len(y)), y, cluster, p==y[:, None], rng, 4096)
    assert groups==51 and discarded==0
    assert np.allclose(val, ref) and np.allclose(z[:, :3], [100., 0., 50.])
    assert np.isclose(z[:, -1].mean(), ref[-1], atol=.3)
    # Double all records in every cluster. Estimates and resamples must stay identical.
    copies = np.tile(np.arange(len(y)), 2)
    def run(ix):
        return cluster_values(ix, y, cluster, p==y[:, None], np.random.default_rng(5), 1024)[1]
    assert np.array_equal(run(copies), run(np.arange(len(y))))
    print("Balanced accuracy and cluster resampling OK")


if __name__ == "__main__":
    test()
