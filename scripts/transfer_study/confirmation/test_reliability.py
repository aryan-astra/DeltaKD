"""Unit checks of beta ranking, leakage boundary and folded decisions."""
from itertools import permutations

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta

from confirmation.reliability import blend, reliability, rank_probability


def main():
    for n in (16,64,256):
        c=np.array([[0,0,0],[n,n,n],[0,n,n//3],[n-1,n-3,n-8],[n//2-1,n//2,n//2+1]])
        p=rank_probability(c,n)
        assert np.allclose(p[:2],1/3)
        for order in permutations(range(3)):
            assert np.allclose(p[:,order],rank_probability(c[:,order],n))
        for k,prob in zip(c,p):
            a=[beta(1+h,1+n-h) for h in k]
            for i in range(3):
                value,err=quad(lambda v:a[i].pdf(v)*a[i-1].cdf(v)*a[i-2].cdf(v),0,1,
                               epsabs=1e-12,epsrel=1e-12,limit=300)
                assert abs(value-prob[i])<1e-10
    rng=np.random.default_rng(139191)
    x=rng.normal(size=(120,9))
    a,b=rng.normal(size=(2,4,9,16))
    s=rng.random((16,3))
    groups=np.repeat(np.arange(4),30)
    c=blend(a,b,s)
    for i in range(4):
        r=s[:,i] if i<3 else s.mean(1)
        t=x[groups==i]
        assert np.allclose(t@c[i],(t@a[i])*(1-r)+(t@b[i])*r,rtol=1e-11,atol=1e-11)
    g=groups[:90]
    y=rng.choice([-1,1],90)
    m=rng.normal(size=(90,2))
    ix=np.stack([np.r_[0:16,30:46,60:76]]*2)
    q,r=reliability(m,g,ix,y[ix])
    unobserved=np.setdiff1d(np.arange(90),ix[0])
    y[unobserved]*=-1
    u,v=reliability(m,g,ix,y[ix])
    assert np.array_equal(q,u) and np.array_equal(r,v)
    shifted=m+np.array([[-3.,1.5],[.75,-6.],[1.,1.]])[g]
    assert np.array_equal(reliability(shifted,g,ix,y[ix])[0],q)
    for wrong in ((np.array([-1,2,3]),16),(np.array([2,2,22]),16),
                  (np.array([4,2]),8),(np.array([2.,3.,4.]),8)):
        try:
            rank_probability(*wrong)
            raise AssertionError("Accepted invalid counts")
        except ValueError:
            pass
    print("45 independent beta integrals and permutation, folding, access and offset checks passed")


if __name__=="__main__":
    main()
