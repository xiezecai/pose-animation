"""Independently audit the completed cache, metric tables and exported motions."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'data/manifest.json').read_text())
df=pd.read_csv(ROOT/'experiments/pilot/results/per_sequence.csv',dtype={'id':str})
mp=[11,13,15,12,14,16,23,25,27,24,26,28]
gt=[2,4,6,1,3,5,8,10,12,7,9,11]
parents=[-1,0,1,1,3,4,1,6,7,0,9,10,0,12,13]
lengths=np.array([.48,.25,.20,.30,.26,.20,.30,.26,.13,.43,.43,.13,.43,.43])
test=[r for r in manifest if r['split']=='test'];tune=[r for r in manifest if r['split']=='tune']
assert not ({r['id'] for r in test}&{r['id'] for r in tune})
assert len(df)==4*len(test)
records=[]
for r in manifest:
    sid=r['id'];cache=np.load(ROOT/'experiments/pilot/results/cache'/f'{sid}.npz')
    assert len(cache['xy'])==r['nframes']==len(cache['gt'])
    assert cache['xy'].shape[1:]==(33,2)
    assert cache['gt'].shape[1:]==(13,2)
    assert len(cache['inference_ms'])==r['nframes']
    if r['split']!='test':continue
    bbox=cache['bbox'].astype(np.float64)
    scale=np.linalg.norm(bbox[:,2:]-bbox[:,:2],axis=1)
    vis=cache['visible'][:,gt].astype(bool)
    for method in ['raw','ema','one_euro','constrained']:
        anim=np.load(ROOT/'experiments/pilot/results/animations'/f'{sid}_{method}.npz')
        pred=anim['xy'][:,mp];truth=cache['gt'][:,gt]
        valid=vis&np.isfinite(pred).all(axis=2)
        err=np.linalg.norm(pred-truth,axis=2)/scale[:,None]
        row=df[(df.id==sid)&(df.method==method)].iloc[0]
        nme=np.mean(err[valid]) if valid.any() else np.nan
        assert np.isclose(row.nme,nme,equal_nan=True),(sid,method,row.nme,nme)
        assert np.isclose(row.pck05,((err<.05)&valid).sum()/vis.sum())
        assert np.isclose(row.coverage,valid.sum()/vis.sum())
        pos=anim['positions'];bl=np.linalg.norm(pos[:,1:]-pos[:,np.array(parents[1:])],axis=2)
        if np.isfinite(bl).any():assert np.nanmax(np.abs(bl-lengths))<1e-10
        if method=='constrained':
            for (a,b,c),cap in zip([(3,4,5),(6,7,8),(9,10,11),(12,13,14)],[150,150,155,155]):
                u=pos[:,b]-pos[:,a];v=pos[:,c]-pos[:,b]
                cos=np.sum(u*v,axis=1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
                bend=np.degrees(np.arccos(np.clip(cos,-1,1)))
                if np.isfinite(bend).any():assert np.nanmax(bend)<=cap+1e-6
    a=np.load(ROOT/'experiments/pilot/results/animations'/f'{sid}_one_euro.npz')['xy']
    b=np.load(ROOT/'experiments/pilot/results/animations'/f'{sid}_constrained.npz')['xy']
    assert np.array_equal(a,b,equal_nan=True)
    records.append({'id':sid,'frames':r['nframes'],'passed':True})
result={'status':'passed','tune_sequences':len(tune),'test_sequences':len(test),
    'test_frames':sum(r['nframes'] for r in test),'metric_rows':len(df),'checks':
    ['disjoint selection splits','all manifest caches present','frame/landmark dimensions',
     'independent NME/PCK/coverage recomputation for every method and clip',
     'fixed bone lengths in all exported animations','all constrained elbow/knee flexion limits','identical 2D predictions for One Euro and Constrained'],
    'sequences':records}
(ROOT/'experiments/pilot/results/audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='sequences'},indent=2))
