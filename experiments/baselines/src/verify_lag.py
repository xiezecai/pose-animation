"""Verify promised delay, no missing-frame imputation and rigid FK invariants."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from lag_sweep import window_filter
from motion import retarget,fk,PARENT,LENGTH
rng=np.random.default_rng(4);x=rng.normal(size=(60,15,3))*.1
for radius in [1,2]:
    full=window_filter(x,radius=radius)
    for prefix in [10,20,40]:
        partial=window_filter(x[:prefix],radius=radius)
        assert np.allclose(full[:prefix-radius],partial[:prefix-radius])
    const=np.ones_like(x);assert np.allclose(window_filter(const,radius=radius),const)
missing=x.copy();missing[12]=np.nan;assert np.isnan(window_filter(missing)[12]).all()
rig,q=retarget(window_filter(x),True)
assert np.max(np.abs(fk(q)-rig))<1e-10
assert np.max(np.abs(np.linalg.norm(rig[:,1:]-rig[:,PARENT[1:]],axis=-1)-LENGTH[1:]))<1e-10
print('PASS: bounded lookahead, constant preservation, missing-frame policy and FK')
