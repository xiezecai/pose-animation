"""Development-only reliability-conditioned local polynomial refinement.

Five samples, two-frame lookahead. No annotations or fitted training parameters.
This prototype does not replace the frozen CGTR test configuration.
"""
import numpy as np


def refine_motion(x, confidence, power=2., curvature=.01, ridge=.1):
    out=x.copy()
    for t in range(len(x)):
        lo=max(0,t-2); hi=min(len(x),t+3)
        z=x[lo:hi]; c=np.clip(confidence[lo:hi],.01,1.)
        u=np.arange(lo,hi)-t
        design=np.column_stack([np.ones(len(u)),u,u*u])
        for j in range(x.shape[1]):
            if not np.isfinite(z[:,j]).all():continue
            w=c[:,j]**power
            a=design.T@(w[:,None]*design)+np.diag([1e-8,1e-6,ridge])
            beta=np.linalg.solve(a,design.T@(w[:,None]*z[:,j]))
            base=np.average(z[:,j],axis=0,weights=w)
            # Only reliable, curved motion activates the higher-bandwidth fit.
            reliability=np.min(c[:,j])
            bend=np.linalg.norm(beta[2])
            amount=reliability*bend/(bend+curvature)
            out[t,j]=(1-amount)*base+amount*beta[0]
    return out


def event_guard(x, confidence, drop=.4, recovery=2, enabled=True):
    """Event-triggered confidence-collapse guard with bounded-window refinement.

    A fall below .1 and by more than drop from the previous three-frame median
    activates hold protection. Exit above .2; blend back over recovery frames.
    Constant low confidence alone does not activate the guard.
    """
    from refine import cgtr_stable
    y=x.copy()
    if enabled:
        for j in range(x.shape[1]):
            active=False;anchor=None;recover=recovery
            for t in range(1,len(x)):
                if not np.isfinite(x[t,j]).all():
                    active=False;anchor=None;continue
                past=confidence[max(0,t-3):t,j]
                trigger=confidence[t,j]<.1 and np.median(past)-confidence[t,j]>drop
                if not active and trigger and np.isfinite(y[t-1,j]).all():
                    anchor=y[t-1,j].copy();active=True;recover=0
                if active and confidence[t,j]>.2:active=False
                if active:y[t,j]=anchor
                elif anchor is not None and recover<recovery:
                    recover+=1;mix=recover/max(recovery,1)
                    y[t,j]=(1-mix)*anchor+mix*x[t,j]
    return cgtr_stable(y,confidence,sigma=4.,power=.5,protect=1.,history=3)


def guarded_refine(x, confidence, threshold=.2, decay=.6):
    """Causal low-confidence replacement followed by a symmetric box window.

    Low-confidence runs use decaying velocity from the last two reliable samples.
    Reliable reappearance blends over three frames. Missing detections stay missing.
    """
    y=x.copy()
    for j in range(x.shape[1]):
        last=None; previous=None; gap=0; recovery=3; anchor=None
        for t in range(len(x)):
            if not np.isfinite(x[t,j]).all():continue
            reliable=confidence[t,j]>=threshold
            if not reliable and last is not None:
                gap+=1;recovery=0
                velocity=np.zeros(x.shape[-1]) if previous is None else (x[last,j]-x[previous,j])/(last-previous)
                # Finite displacement budget prevents unbounded drift.
                y[t,j]=x[last,j]+velocity*sum(decay**k for k in range(gap))
                anchor=y[t,j].copy()
            elif reliable:
                if recovery<3 and anchor is not None:
                    recovery+=1; mix=recovery/3
                    y[t,j]=(1-mix)*anchor+mix*x[t,j]
                previous=last;last=t;gap=0
    out=y.copy()
    for t in range(len(y)):
        w=y[max(0,t-2):min(len(y),t+3)]
        if np.isfinite(w).all():out[t]=np.mean(w,axis=0)
    return out
