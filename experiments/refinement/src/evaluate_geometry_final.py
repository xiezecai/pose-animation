from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import source_rig,LENGTH,PARENT
from confirm import filtered,CONFIGS
from kinematics import estimate_lengths,proportional_retarget,contact_root,slip_metrics
records=[r for r in json.loads((R/'experiments/refinement/splits.json').read_text()) if r['split']=='final_test'];rows=[];slips=[]
for r in records:
 d=np.load(R/'experiments/refinement/results/cache/full'/f"{r['id']}.npz");p=source_rig(d['world']);clean=filtered(p,CONFIGS['mean5']);subject=estimate_lengths(p)
 estimated=np.c_[np.zeros(len(p)),np.linalg.norm(p[:,1:]-p[:,PARENT[1:]],axis=-1)]
 variants={'raw_estimates':p,'fixed':proportional_retarget(clean,LENGTH)[0],'framewise':proportional_retarget(clean,estimated)[0],'calibrated':proportional_retarget(clean,subject)[0]}
 for name,q in variants.items():
  lengths=np.linalg.norm(q[:,1:]-q[:,PARENT[1:]],axis=-1);ref=subject[1:]
  delta=lengths-ref;drift=lengths-np.nanmedian(lengths,axis=0)
  rows.append(dict(id=r['id'],method=name,drift_abs_mean=np.nanmean(np.abs(drift)),drift_std=np.nanmean(np.nanstd(lengths,axis=0)),relative_drift_percent=np.nanmean(np.abs(drift)/ref)*100,calibration_deviation_percent=np.nanmean(np.abs(delta)/ref)*100))
 base=variants['calibrated'];world,root,contacts=contact_root(base)
 unlocked,_,_=contact_root(base,locked=False)
 for name,q in [('stationary_root',base),('integrated',unlocked),('locked',world)]:
  slips.append(dict(id=r['id'],method=name,contact_frame_fraction=contacts.any(axis=1).mean(),total_frames=len(q),**slip_metrics(q,contacts)))
pd.DataFrame(rows).to_csv(R/'experiments/refinement/results/bone_final.csv',index=False)
pd.DataFrame(slips).to_csv(R/'experiments/refinement/results/contact_final.csv',index=False)
print(pd.DataFrame(rows).groupby('method').mean(numeric_only=True).to_string());print(pd.DataFrame(slips).groupby('method').mean(numeric_only=True).to_string())
