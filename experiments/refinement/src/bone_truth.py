from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3]
# shoulders-elbows-wrists and hips-knees-ankles; four bilateral limb chains.
mp=[(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28)]
gt=[(5,6),(6,7),(2,3),(3,4),(11,12),(12,13),(8,9),(9,10)]
fixed=np.array([.30,.26,.30,.26,.43,.43,.43,.43])*1000
rows=[]
for sid in ['TS2','TS3','TS4','TS6']:
 d=np.load(R/f'experiments/refinement/results/mpi3dhp/{sid}.npz');p=d['world']*1000;g=d['gt3'];valid=d['valid'].astype(bool)
 lengths=np.stack([np.linalg.norm(p[:,a]-p[:,b],axis=-1) for a,b in mp],axis=1)
 truth=np.stack([np.linalg.norm(g[:,a]-g[:,b],axis=-1) for a,b in gt],axis=1)
 calibrated=np.nanmedian(lengths[:30],axis=0)
 for name,estimate in [('fixed',np.broadcast_to(fixed,lengths.shape)),('framewise',lengths),('calibrated',np.broadcast_to(calibrated,lengths.shape))]:
  # Evaluate after the 30-frame observation-only calibration interval.
  mask=valid&(np.arange(len(p))>=30)&np.isfinite(estimate).all(axis=1)
  err=np.abs(estimate[mask]-truth[mask])
  rows.append(dict(subject=sid,method=name,frames=int(mask.sum()),length_mae_mm=np.mean(err),relative_error_percent=np.mean(err/truth[mask])*100,temporal_std_mm=np.mean(np.std(estimate[mask],axis=0))))
df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/results/bone_truth.csv',index=False);print(df.to_string(index=False))
