from pathlib import Path
import sys,json,argparse
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import MP
from confirm import filtered,CONFIGS
from refine import cgtr_stable
# Test-set official relevant order: head,neck,R arm,L arm,R leg,L leg,pelvis,spine,head.
GT=np.array([5,6,7,2,3,4,11,12,13,8,9,10])
def run(split):
 rows=[]
 for r in json.loads((R/'experiments/refinement/mpi3dhp_subset.json').read_text()):
  if r['split']!=split:continue
  d=np.load(R/'experiments/refinement/results/mpi3dhp'/f"{r['subject']}.npz");world=d['world']*1000;world-=np.mean(world[:,[23,24]],axis=1)[:,None]
  gt=d['gt3'][:,GT]-d['gt3'][:,14,None];valid=d['valid'].astype(bool)
  for name in ['raw','mean5','gaussian5','cgtr']:
   p=cgtr_stable(world,d['visibility'],sigma=4,power=.5,protect=1,history=3) if name=='cgtr' else filtered(world,CONFIGS[name])
   p=p[:,MP];mask=valid&np.isfinite(p).all(axis=(1,2));error=np.linalg.norm(p-gt,axis=-1)
   # Position increments per original frame interval: no unverified fps conversion.
   gaps=np.diff(d['frames']);vmask=mask[1:]&mask[:-1]&(gaps==1)
   velocity_error=np.linalg.norm(np.diff(p,axis=0)-np.diff(gt,axis=0),axis=-1)
   rows.append(dict(subject=r['subject'],method=name,input_frames=len(p),valid_frames=int(mask.sum()),mpjpe_mm=np.mean(error[mask]),mpjve_mm_per_frame=np.mean(velocity_error[vmask]) if vmask.any() else np.nan,velocity_pairs=int(vmask.sum())))
 df=pd.DataFrame(rows);df.to_csv(R/f'experiments/refinement/results/mpi3dhp_{split}.csv',index=False);print(df.to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',default='development');run(p.parse_args().split)
