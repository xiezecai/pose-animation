"""Common-input evaluation of latency-matched smoothing and rig ablations."""
from pathlib import Path
import sys,json,time,argparse,hashlib
import numpy as np,pandas as pd
from scipy.ndimage import median_filter
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/baselines';sys.path.insert(0,str(ROOT/'src'))
from motion import MP,GT,PARENT,LENGTH,source_rig,retarget,angles,smooth
from evaluate import accuracy,TRIPLES,lag_frames,RIG_TRIPLES
from lag_sweep import window_filter
from filters import predictive_euro

CONFIGS={
 'raw':{'kind':'raw','delay':0},
 'ema':{'kind':'ema','alpha':.8,'delay':0},
 'one_euro':{'kind':'one_euro','mincutoff':4.,'beta':5.,'delay':0},
 'predictive':{'kind':'predictive','mincutoff':2.,'beta':1.,'lead':1.,'delay':0},
 'mean5':{'kind':'mean','radius':2,'delay':2},
 'median5':{'kind':'median','radius':2,'delay':2},
 'quadratic5':{'kind':'window','radius':2,'sigma':1.2,'blend':1.,'adaptive':False,'order':2,'delay':2},
 'gaussian3':{'kind':'window','radius':1,'sigma':1.2,'blend':1.,'adaptive':False,'order':0,'delay':1},
 'gaussian5':{'kind':'window','radius':2,'sigma':1.2,'blend':1.,'adaptive':False,'order':0,'delay':2},
 'complete':{'kind':'mean','radius':2,'delay':2,'constraint':True}}

def filtered(x,c):
    c=c.copy();kind=c.pop('kind');c.pop('delay');c.pop('constraint',None)
    if kind=='window':return window_filter(x,**c)
    if kind=='predictive':return predictive_euro(x,**c)
    if kind in ['mean','median']:
        out=x.copy();r=c['radius']
        for t in range(len(x)):
            w=x[max(0,t-r):min(len(x),t+r+1)]
            if np.isfinite(w).all():out[t]=np.mean(w,axis=0) if kind=='mean' else np.median(w,axis=0)
        return out
    return smooth(x,kind,**c)

def evaluate(split):
    if split=='final_test':
        lock=json.loads((BASELINES/'locked_method.json').read_text());assert lock['configs']==CONFIGS
    records=[r for r in json.loads((BASELINES/'splits.json').read_text()) if r['split']==split]
    rows=[];out=BASELINES/'results'/split;out.mkdir(exist_ok=True)
    for r in records:
        d=np.load(BASELINES/'results/cache/full'/f"{r['id']}.npz");s=float(d['image_scale']);x=d['xy']/s
        gt=d['gt'][:,GT].astype(float);gt[~d['visible'][:,GT].astype(bool)]=np.nan;ga=angles(gt,TRIPLES)
        source=source_rig(d['world'])
        for name,c in CONFIGS.items():
            start=time.perf_counter();p=filtered(x,c)*s;world=filtered(source,c);rig,q=retarget(world,c.get('constraint',False));post=(time.perf_counter()-start)*1000/len(x)
            pa=angles(p[:,MP],TRIPLES);ra=angles(rig,RIG_TRIPLES)
            lengths=np.linalg.norm(rig[:,1:]-rig[:,PARENT[1:]],axis=-1)
            valid=np.isfinite(ra);viol=(180-ra)>np.array([150,150,155,155])+1e-6
            rows.append(dict(id=r['id'],action=r['action'],method=name,**accuracy(d,p),
                angle_mae=float(np.nanmean(np.abs(pa-ga))),image_accel=float(np.sqrt(np.nanmean(np.diff(p[:,MP]/s,n=2,axis=0)**2))),
                rig_accel=float(np.sqrt(np.nanmean(np.diff(ra,n=2,axis=0)**2))),lag_frames=lag_frames(pa,ga),
                violation=float(np.sum(viol&valid)/max(valid.sum(),1)),bone_error=float(np.nanmax(np.abs(lengths-LENGTH[1:]))),
                buffering_frames=c['delay'],post_ms=post,processing_ms=float(np.mean(d['processing_ms'][5:])),frames=len(x)))
            if split=='final_test' and name in ['raw','complete']:
                anim=out/'animations';anim.mkdir(exist_ok=True);np.savez_compressed(anim/f"{r['id']}_{name}.npz",positions=rig,local_quaternions=q,xy=p,angles=ra)
        print(split,r['id'],flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'per_sequence.csv',index=False)
    summary=df.groupby('method').mean(numeric_only=True);summary.to_csv(out/'summary.csv')
    rng=np.random.default_rng(20261202);indices=rng.integers(0,len(records),(5000,len(records)));cis=[]
    for base in ['raw','mean5','median5','quadratic5','one_euro']:
        for metric in ['nme','pck05','angle_mae','rig_accel','lag_frames']:
            pivot=df.pivot(index='id',columns='method',values=metric);delta=(pivot['complete']-pivot[base]).to_numpy();boots=np.nanmean(delta[indices],axis=1)
            cis.append(dict(baseline=base,metric=metric,difference=float(np.nanmean(delta)),lower=float(np.quantile(boots,.025)),upper=float(np.quantile(boots,.975))))
    pd.DataFrame(cis).to_csv(out/'paired_intervals.csv',index=False)
    print(summary[['nme','pck05','angle_mae','rig_accel','buffering_frames']].to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',default='validation');a=p.parse_args();evaluate(a.split)
