"""Proportion calibration and contact-conditioned root integration."""
import numpy as np
from motion import PARENT,LENGTH,retarget

def estimate_lengths(source, calibration_frames=30):
    lengths=np.linalg.norm(source[:,1:]-source[:,PARENT[1:]],axis=-1)
    valid=np.flatnonzero(np.isfinite(lengths).all(axis=1))[:calibration_frames]
    if not len(valid):return LENGTH.copy()
    result=np.r_[0,np.median(lengths[valid],axis=0)]
    return np.maximum(result,np.r_[0,np.full(14,.01)])

def proportional_retarget(source, lengths, constrained=True):
    fixed,q=retarget(source,constrained)
    out=fixed.copy();lengths=np.broadcast_to(lengths,(len(source),15))
    for j in range(1,15):
        direction=(fixed[:,j]-fixed[:,PARENT[j]])/LENGTH[j]
        out[:,j]=out[:,PARENT[j]]+lengths[:,j,None]*direction
    return out,q

def contact_root(p, fps=30., speed_threshold=.25, height_threshold=.08, locked=True):
    """Contact flags from root-relative ankle speed/height; integrate root increments.

    A stance foot's local displacement is canceled by root translation. During
    flight, constant root velocity is carried forward. This estimates relative
    trajectory only; external heading, scale and drift remain unresolved.
    """
    feet=p[:,[11,14]];n=len(p);root=np.zeros((n,3));contacts=np.zeros((n,2),bool)
    anchors=np.full((2,3),np.nan);velocity=np.zeros(3);previous=np.zeros(2,bool)
    for t in range(n):
        if not np.isfinite(feet[t]).all():
            if t:root[t]=root[t-1]
            previous[:]=False;continue
        if t==0 or not np.isfinite(feet[t-1]).all():speed=np.zeros(2)
        else:speed=np.linalg.norm(feet[t]-feet[t-1],axis=-1)*fps
        low=feet[t,:,2]-np.min(feet[t,:,2])<height_threshold
        contacts[t]=low&(speed<speed_threshold)
        if t:
            active=contacts[t]&previous
            if active.any():velocity=-np.mean(feet[t,active]-feet[t-1,active],axis=0)
            root[t]=root[t-1]+velocity
        for k in range(2):
            if contacts[t,k] and not previous[k]:anchors[k]=root[t]+feet[t,k]
        active=contacts[t]&previous
        if locked and active.any():root[t]=np.mean(anchors[active]-feet[t,active],axis=0)
        previous=contacts[t].copy()
    return p+root[:,None,:],root,contacts

def slip_metrics(world,contacts,fps=30.,threshold=.05):
    speed=np.linalg.norm(np.diff(world[:,[11,14]],axis=0),axis=-1)*fps
    eligible=contacts[1:]&contacts[:-1]&np.isfinite(speed)
    return {'contact_pairs':int(eligible.sum()),'slip_fraction':float(np.mean(speed[eligible]>threshold)) if eligible.any() else float('nan'),
            'contact_speed':float(np.mean(speed[eligible])) if eligible.any() else float('nan')}
