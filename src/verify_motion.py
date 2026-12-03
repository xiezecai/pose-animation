"""Numerical invariants and an adversarial over-flexed chain (not paper data)."""
import numpy as np
from motion import retarget,fk,LENGTH,PARENT,angles,smooth
rng=np.random.default_rng(19)
p=rng.normal(size=(25,15,3));p-=p[:,:1]
for constrained in [False,True]:
    out,q=retarget(p,constrained)
    assert np.max(np.abs(fk(q)-out))<1e-10
    lengths=np.linalg.norm(out[:,1:]-out[:,PARENT[1:]],axis=-1)
    assert np.max(np.abs(lengths-LENGTH[1:]))<1e-12
    if constrained:
        bend=180-angles(out,[(3,4,5),(6,7,8),(9,10,11),(12,13,14)])
        assert np.all(bend<np.array([150,150,155,155])+1e-6)
for method in ['raw','ema','one_euro']:
    a=smooth(p,method);b=smooth(p[:10],method)
    assert np.allclose(a[:10],b), 'Future samples affected causal output'
print('PASS: independent FK, bone lengths, joint limits, temporal causality')
