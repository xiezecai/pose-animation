"""Development-only prior/measurement fusion. No final truth used for tuning."""
from pathlib import Path
import numpy as np,pandas as pd,json
R=Path(__file__).resolve().parents[3]
mp=[(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28)]
gt=[(5,6),(6,7),(2,3),(3,4),(11,12),(12,13),(8,9),(9,10)]
prior=np.array([.30,.26,.30,.26,.43,.43,.43,.43])*1000
rows=[]
for sid in ['TS1','TS5']:
 d=np.load(R/f'experiments/refinement/results/mpi3dhp/{sid}.npz');p=d['world']*1000;g=d['gt3']
 lengths=np.stack([np.linalg.norm(p[:,a]-p[:,b],axis=-1) for a,b in mp],axis=1)
 truth=np.stack([np.linalg.norm(g[:,a]-g[:,b],axis=-1) for a,b in gt],axis=1)
 reliability=np.stack([np.minimum(d['visibility'][:30,a],d['visibility'][:30,b]) for a,b in mp],axis=1)
 median=np.nanmedian(lengths[:30],axis=0);cv=np.nanstd(lengths[:30],axis=0)/np.maximum(median,1)
 support=np.nanmedian(reliability,axis=0)/(1+(cv/.1)**2)
 for strength in [0,.1,.25,.5,1]:
  alpha=strength*support;estimate=(1-alpha)*prior+alpha*median
  valid=d['valid'].astype(bool)&(np.arange(len(p))>=30)&np.isfinite(truth).all(axis=1)
  err=abs(estimate-truth[valid])
  rows.append(dict(subject=sid,strength=strength,frames=int(valid.sum()),mae_mm=err.mean(),relative_percent=(err/truth[valid]).mean()*100,mean_observation_weight=alpha.mean()))
df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/results/bone_fusion_development.csv',index=False)
print(df.to_string(index=False));print(df.groupby('strength')[['mae_mm','relative_percent']].mean())
