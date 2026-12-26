"""Simple invariance and guard checks for post-result family uncertainty."""
import numpy as np
from lab.bands import simultaneous


def run():
    g=np.random.default_rng(311)
    z=g.standard_normal((20000,2))
    lo,hi,info,mx=simultaneous(z,np.zeros(2))
    assert info["constant"]==0 and 2.6<info["critical"]<3.0
    t=np.column_stack((3*z[:,1]+2,2-z[:,0],z[:,0],np.ones(len(z))))
    a,b,more,mm=simultaneous(t,np.array([2.,2.,0.,1.]))
    assert np.allclose(mx,mm) and more["constant"]==1
    assert np.isnan(a[-1]) and np.isnan(b[-1])
    assert np.allclose(a[:3],[3*lo[1]+2,2-hi[0],lo[0]])
    assert np.allclose(b[:3],[3*hi[1]+2,2-lo[0],hi[0]])
    assert np.mean(mx>info["critical"])<=.0125
    print("Post-result checks passed")


if __name__=="__main__":
    run()
