"""Synthetic proof check of the training-row rotation and a direct map reconstruction."""
import torch
from rotate_control import mix


def main():
    gen = torch.Generator().manual_seed(247)
    def norm(h,k):
        return torch.randn((h,k),dtype=torch.float64,generator=gen)
    x = norm(450,140)
    h = norm(140,72)
    c = norm(450,6)
    u,s,vt = torch.linalg.svd(x,full_matrices=False)
    v = u.T @ c
    f = x@h
    for keep in (None,v):
        r,d,err = mix(s,keep,13379)
        new = vt.T @ ((r@((s[:,None]*vt)@h))/s[:,None])
        z = x@new
        assert (f.T@f-z.T@z).abs().max()<1e-7
        diff = torch.linalg.norm(c.T@(z-f))
        assert (diff<1e-7) if keep is not None else (diff>1)
        assert torch.linalg.norm(f@f.T-z@z.T)>.1*torch.linalg.norm(f@f.T)
        gram = (r@(u.T@f))@(r@(u.T@f)).T
        assert torch.allclose((u@gram/s)@vt,x@new@new.T,atol=1e-8)
        print("Preserved score span",keep is not None,"max covariance error",float((z.T@z-f.T@f).abs().max()))


if __name__=="__main__":
    main()
