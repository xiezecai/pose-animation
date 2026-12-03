"""Confidence-Gated Trajectory Refinement with bounded two-frame lookahead."""
import numpy as np

def cgtr(x, confidence, radius=2, sigma=1.2, power=1., floor=.05, gate=.4, blend=1., protect=.5):
    """Weighted local trajectory estimate, with confidence-dependent correction.

    Missing detections stay missing. Low-confidence windows fall back to the
    current finite sample; discontinuities in visibility reduce cross-gap mixing.
    No ground-truth inputs, interpolation of missing detections or future beyond r.
    """
    out=x.copy()
    for t in range(len(x)):
        if not np.isfinite(x[t]).all():continue
        lo=max(0,t-radius);hi=min(len(x),t+radius+1)
        wtime=np.exp(-.5*((np.arange(lo,hi)-t)/sigma)**2)
        for j in range(x.shape[1]):
            valid=np.isfinite(x[lo:hi,j]).all(axis=-1)
            c=np.clip(confidence[lo:hi,j],0,1)
            if not valid.all() or np.max(c)<gate:continue
            w=wtime*np.maximum(c,floor)**power
            # Preserve reliable current observations when neighbors lose visibility.
            reliability=np.clip((c[t-lo]-np.min(c))/max(gate,1e-6),0,1)
            amount=blend*(1-protect*reliability)
            estimate=np.average(x[lo:hi,j],axis=0,weights=w)
            out[t,j]=(1-amount)*x[t,j]+amount*estimate
    return out

def cgtr_stable(x, confidence, radius=2, sigma=4., power=2., floor=.15, protect=.5, history=6):
    """Confidence correction on a box base with slowly varying reliability.

    Confidence is stabilized causally. Occluded joints retain their last reliable
    weight rather than abruptly disabling refinement. Window support remains ±2.
    """
    c=np.clip(confidence,floor,1).copy()
    for t in range(1,len(c)):
        c[t]=(1-1/history)*c[t-1]+c[t]/history
    out=x.copy()
    for t in range(len(x)):
        lo=max(0,t-radius);hi=min(len(x),t+radius+1);w=x[lo:hi]
        if not np.isfinite(w).all():continue
        base=np.mean(w,axis=0)
        weight=np.exp(-.5*((np.arange(lo,hi)-t)/sigma)**2)[:,None]*c[lo:hi]**power
        estimate=np.sum(w*weight[:,:,None],axis=0)/np.sum(weight,axis=0)[:,None]
        # Confidence-dependent correction shrinks continuously when support weakens.
        support=np.mean(c[lo:hi],axis=0)
        mix=(1-protect)+protect*support
        out[t]=base+mix[:,None]*(estimate-base)
    return out
