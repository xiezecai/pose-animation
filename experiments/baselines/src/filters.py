"""Causal motion filtering candidates; no label or future frame is accessed."""
import numpy as np

def predictive_euro(x,mincutoff=2.,beta=5.,lead=1.,derivative_cutoff=3.,fps=30.,max_offset=.05):
    out=np.full_like(x,np.nan);state=last=velocity=None
    for t,value in enumerate(x):
        if not np.isfinite(value).all():state=last=velocity=None;continue
        if state is None:
            state=value.copy();last=value.copy();velocity=np.zeros_like(value);out[t]=value;continue
        ad=1/(1+fps/(2*np.pi*derivative_cutoff))
        velocity=ad*(value-last)*fps+(1-ad)*velocity
        # Jointwise speed makes the response invariant to in-plane rotations.
        speed=np.linalg.norm(velocity,axis=-1,keepdims=True)
        cutoff=mincutoff+beta*speed
        alpha=1/(1+fps/(2*np.pi*cutoff))
        state=alpha*value+(1-alpha)*state
        correction=lead*velocity/(2*np.pi*cutoff)
        norm=np.linalg.norm(correction,axis=-1,keepdims=True)
        correction*=np.minimum(1,max_offset/(norm+1e-12))
        out[t]=state+correction;last=value.copy()
    return out

def alpha_beta(x,alpha=.6,beta=.15):
    out=np.full_like(x,np.nan);position=velocity=None
    for t,value in enumerate(x):
        if not np.isfinite(value).all():position=velocity=None;continue
        if position is None:position=value.copy();velocity=np.zeros_like(value)
        else:
            prediction=position+velocity;innovation=value-prediction
            position=prediction+alpha*innovation;velocity=velocity+beta*innovation
        out[t]=position
    return out
