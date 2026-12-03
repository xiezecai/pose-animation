import numpy as np
from filters import predictive_euro,alpha_beta
rng=np.random.default_rng(7);x=rng.normal(size=(80,12,2))*.01
for fn in [predictive_euro,alpha_beta]:
    full=fn(x);prefix=fn(x[:40]);assert np.allclose(full[:40],prefix)
    constant=np.ones((80,12,2))*.3;assert np.allclose(fn(constant),constant)
    missing=x.copy();missing[20]=np.nan;y=fn(missing)
    assert np.isnan(y[20]).all() and np.isfinite(y[21:]).all()
print('PASS: causal prefix equality, static-pose preservation, missing-frame reset')
