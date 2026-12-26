"""Numerical fixtures for the stand-alone inference audit, independent of study labels."""
import numpy as np
from verify_effects import effects, bootstrap, N


def test():
    data = {k:np.ones((3,32,N), dtype=np.uint8) for k in ("aligned","gold","gold_matched",
          "reverse","score","score_matched","null0","null1","null2","gold20","gold28")}
    data["score"][:,:8] = 0
    data["null0"][0] = 0
    data["ordered25"] = np.zeros((1,N),dtype="d")
    data["ordered28"] = np.ones((1,N),dtype="d")
    data["adapter_scores"] = np.ones((5,N),dtype="d")
    data["adapter_features"] = data["adapter_scores"].copy()
    data["adapter_scores"][:2] = 0
    d = effects(data)
    f,c = bootstrap(d,384)
    keys = list(d)
    assert len(keys)==10
    assert np.allclose(f[:,keys.index("aligned - score")],25.)
    assert np.allclose(f[:,keys.index("aligned - null")],100./9.)
    assert np.allclose(c[:,keys.index("ordered25 - ordered28")],-100.)
    assert np.allclose(f[:,keys.index("adapter features - scores")],40.)
    assert np.std(c[:,keys.index("adapter features - scores")])>10.
    assert np.std(c[:,keys.index("aligned - gold")])==0.
    print("Independent effect calculations, joint resampling and signs passed")


if __name__=="__main__":
    test()
