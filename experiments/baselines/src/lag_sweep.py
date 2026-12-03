"""Explicit fixed-lag filters; latency is part of the algorithm, not hidden."""
from pathlib import Path
import sys,json,itertools
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from motion import MP,GT,angles
from evaluate import accuracy,TRIPLES
BASELINES=ROOT/'experiments/baselines'

def window_filter(x,radius=2,sigma=1.,blend=1.,adaptive=False,visibility=None,order=0):
    out=x.copy()
    for t in range(len(x)):
        lo=max(0,t-radius);hi=min(len(x),t+radius+1)
        if not np.isfinite(x[lo:hi]).all():continue
        dt=np.arange(lo,hi)-t;weight=np.exp(-.5*(dt/sigma)**2)
        for j in range(x.shape[1]):
            w=weight.copy()
            if visibility is not None:w*=np.clip(visibility[lo:hi,j],.1,1)
            if order==0:estimate=np.average(x[lo:hi,j],axis=0,weights=w)
            else:
                design=np.vander(dt,N=min(order+1,len(dt)),increasing=True)
                fit=np.linalg.lstsq(design*np.sqrt(w[:,None]),x[lo:hi,j]*np.sqrt(w[:,None]),rcond=None)[0]
                estimate=fit[0]
            factor=blend
            if adaptive and hi-lo>=3:
                # Suppress smoothing where the local direction changes sharply.
                motion=np.diff(x[lo:hi,j],axis=0)
                coherence=np.linalg.norm(np.sum(motion,axis=0))/(np.sum(np.linalg.norm(motion,axis=1))+1e-8)
                factor*=.25+.75*coherence
            out[t,j]=(1-factor)*x[t,j]+factor*estimate
    return out

if __name__=='__main__':
    records=[r for r in json.loads((BASELINES/'splits.json').read_text()) if r['split']=='validation']
    configs=[dict(radius=r,sigma=s,blend=b,adaptive=a,order=o) for r,s,b,a,o in itertools.product([1,2],[.7,1.2],[.5,1.],[False,True],[0,2])]
    rows=[]
    for record in records:
        d=np.load(BASELINES/'results/cache/full'/f"{record['id']}.npz");scale=float(d['image_scale']);x=d['xy']/scale
        gt=d['gt'][:,GT].astype(float);gt[~d['visible'][:,GT].astype(bool)]=np.nan;ga=angles(gt,TRIPLES)
        for idx,c in enumerate(configs):
            pred=window_filter(x,**c)*scale;pa=angles(pred[:,MP],TRIPLES)
            rows.append(dict(id=record['id'],config=idx,params=json.dumps(c),**accuracy(d,pred),angle_mae=float(np.nanmean(np.abs(pa-ga))),angle_accel=float(np.sqrt(np.nanmean(np.diff(pa,n=2,axis=0)**2))),image_accel=float(np.sqrt(np.nanmean(np.diff(pred[:,MP]/scale,n=2,axis=0)**2)))))
        print('fixed-lag validation',record['id'],flush=True)
    df=pd.DataFrame(rows);df.to_csv(BASELINES/'results/lag_trials.csv',index=False)
    summary=df.groupby(['config','params']).mean(numeric_only=True).reset_index();summary.to_csv(BASELINES/'results/lag_summary.csv',index=False)
    print(summary.nsmallest(10,'nme')[['params','nme','pck05','angle_mae','angle_accel','image_accel']].to_string(index=False))
