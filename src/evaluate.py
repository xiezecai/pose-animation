"""Held-out evaluation. Select parameters only using the frozen tuning split."""
from pathlib import Path
import json,time,itertools
import numpy as np
import pandas as pd
from motion import MP,GT,PARENT,LENGTH,smooth,source_rig,retarget,angles,fk
ROOT=Path(__file__).resolve().parents[1]
TRIPLES=[(0,1,2),(3,4,5),(6,7,8),(9,10,11)]
RIG_TRIPLES=[(3,4,5),(6,7,8),(9,10,11),(12,13,14)]

def scale_of(d):
    b=d['bbox'].astype(np.float64)
    return np.sqrt((b[:,2]-b[:,0])**2+(b[:,3]-b[:,1])**2)

def prediction(d,method,params):
    # Image dimensions are available at inference; no annotation enters filtering.
    s=float(d['image_scale'])
    return smooth(d['xy']/s,method,**params)*s

def accuracy(d,p):
    scale=scale_of(d)
    valid=d['visible'][:,GT].astype(bool)&(np.isfinite(scale)&(scale>0))[:,None]
    detected=np.isfinite(p[:,MP]).all(axis=-1)
    err=np.linalg.norm(p[:,MP]-d['gt'][:,GT],axis=-1)/np.where(scale>0,scale,np.nan)[:,None]
    use=valid&detected
    return dict(nme=float(np.mean(err[use])) if use.any() else np.nan,
        pck05=float(np.sum((err<.05)&use)/max(valid.sum(),1)),
        pck10=float(np.sum((err<.10)&use)/max(valid.sum(),1)),
        coverage=float(np.sum(use)/max(valid.sum(),1)),
        visible_count=int(valid.sum()),detected_visible_count=int(use.sum()),invalid_scale_frames=int(np.sum(~np.isfinite(scale)|(scale<=0))))

def lag_frames(pred,truth):
    values=[]
    for j in range(pred.shape[1]):
        scores=[]
        for lag in range(-10,11):
            a=pred[max(lag,0):len(pred)+min(lag,0),j]
            b=truth[max(-lag,0):len(truth)-max(lag,0),j]
            valid=np.isfinite(a)&np.isfinite(b)
            if valid.sum()<15 or np.std(b[valid])<5 or np.std(a[valid])<1:
                scores.append(-np.inf)
            else:scores.append(np.corrcoef(a[valid],b[valid])[0,1])
        if np.isfinite(scores).any():values.append(int(np.argmax(scores))-10)
    return float(np.median(values)) if values else np.nan

def tune(manifest):
    data=[np.load(ROOT/'experiments/pilot/results/cache'/f"{r['id']}.npz") for r in manifest if r['split']=='tune']
    candidates={'ema':[dict(alpha=a) for a in [.2,.4,.6,.8]],
        'one_euro':[dict(mincutoff=c,beta=b) for c,b in itertools.product([.5,1.,2.,4.],[0.,.2,1.,5.])]}
    chosen={};rows=[]
    for method,grid in candidates.items():
        scores=[]
        for params in grid:
            score=float(np.nanmean([accuracy(d,prediction(d,method,params))['nme'] for d in data]))
            scores.append(score);rows.append(dict(method=method,params=params,nme=score))
        chosen[method]=grid[int(np.nanargmin(scores))]
    (ROOT/'experiments/pilot/results/tuning.json').write_text(json.dumps(dict(selected=chosen,trials=rows),indent=2))
    return chosen

def evaluate():
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    params=tune(manifest);rows=[];inference_times=[];decode_times=[]
    animations=ROOT/'experiments/pilot/results/animations';animations.mkdir(exist_ok=True)
    for record in manifest:
        if record['split']!='test':continue
        sid=record['id'];d=np.load(ROOT/'experiments/pilot/results/cache'/f'{sid}.npz')
        inference_times.extend(d['inference_ms'][5:].tolist());decode_times.extend(d['decode_ms'][5:].tolist())
        truth=d['gt'][:,GT].astype(float);truth[~d['visible'][:,GT].astype(bool)]=np.nan
        truth_angles=angles(truth,TRIPLES)
        source=source_rig(d['world'])
        for name in ['raw','ema','one_euro','constrained']:
            method='one_euro' if name=='constrained' else name
            par=params.get(method,{})
            start=time.perf_counter()
            p=prediction(d,method,par)
            filtered=smooth(source,method,**par)
            target,quats=retarget(filtered,name=='constrained')
            post_ms=(time.perf_counter()-start)*1000/len(source)
            reconstructed=fk(quats)
            has_pose=bool(np.isfinite(target).any())
            fk_error=float(np.nanmax(np.abs(reconstructed-target))) if has_pose else np.nan
            if has_pose:assert fk_error<1e-8,(sid,name,fk_error)
            bone_lengths=np.linalg.norm(target[:,1:]-target[:,PARENT[1:]],axis=-1)
            bone_err=float(np.nanmax(np.abs(bone_lengths-LENGTH[1:])/LENGTH[1:])) if has_pose else np.nan
            target_angles=angles(target,RIG_TRIPLES)
            bend=180-target_angles
            violation=np.isfinite(bend)&(bend>np.array([150,150,155,155])+1e-6)
            pa=angles(p[:,MP],TRIPLES)
            source_lengths=np.linalg.norm(filtered[:,1:]-filtered[:,PARENT[1:]],axis=-1)
            cv=np.nanstd(source_lengths,axis=0)/(np.nanmean(source_lengths,axis=0)+1e-9)
            row=dict(id=sid,action=record['action'],method=name,nframes=len(source),**accuracy(d,p),
                angle_mae_deg=float(np.nanmean(np.abs(pa-truth_angles))),
                lag_frames=lag_frames(pa,truth_angles),
                angular_accel_rms=float(np.sqrt(np.nanmean(np.diff(target_angles,n=2,axis=0)**2))),
                source_bone_cv=float(np.nanmean(cv)),target_bone_rel_max=bone_err,
                violation_rate=float(violation.sum()/max(np.isfinite(bend).sum(),1)),
                inference_ms=float(np.mean(d['inference_ms'][5:])),
                decode_ms=float(np.mean(d['decode_ms'][5:])),post_ms=post_ms,fk_error=fk_error)
            rows.append(row)
            np.savez_compressed(animations/f'{sid}_{name}.npz',source=source,filtered=filtered,
                positions=target,local_quaternions=quats,xy=p,angles=target_angles)
        print('evaluated',sid,flush=True)
    df=pd.DataFrame(rows);df.to_csv(ROOT/'experiments/pilot/results/per_sequence.csv',index=False)
    summary=df.groupby('method').mean(numeric_only=True)
    summary.to_csv(ROOT/'experiments/pilot/results/summary.csv')
    timing={}
    for name,values in [('inference',inference_times),('decode',decode_times)]:
        timing[name]={'mean_ms':float(np.mean(values)),'median_ms':float(np.median(values)),
            'p95_ms':float(np.quantile(values,.95)),'samples':len(values)}
    for method in ['raw','ema','one_euro','constrained']:
        subset=df[df.method==method]
        post=float(np.average(subset.post_ms,weights=subset.nframes))
        timing[method]={'post_mean_ms':post,'processing_fps':1000/(post+timing['inference']['mean_ms']+timing['decode']['mean_ms'])}
    (ROOT/'experiments/pilot/results/timing.json').write_text(json.dumps(timing,indent=2))
    rng=np.random.default_rng(20261201);intervals=[]
    for method in ['ema','one_euro','constrained']:
        for metric in ['nme','pck05','angle_mae_deg','angular_accel_rms','lag_frames']:
            pivot=df.pivot(index='id',columns='method',values=metric)
            delta=(pivot[method]-pivot['raw']).dropna().to_numpy()
            boots=np.mean(rng.choice(delta,(2000,len(delta)),replace=True),axis=1)
            intervals.append(dict(method=method,metric=metric,delta=float(delta.mean()),
                lower=float(np.quantile(boots,.025)),upper=float(np.quantile(boots,.975)),n=len(delta)))
    pd.DataFrame(intervals).to_csv(ROOT/'experiments/pilot/results/paired_bootstrap.csv',index=False)
    print(summary.to_string())
if __name__=='__main__':evaluate()
