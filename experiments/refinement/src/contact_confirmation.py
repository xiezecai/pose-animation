from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import source_rig,PARENT,angles
from evaluate import RIG_TRIPLES
from confirm import filtered,CONFIGS
from kinematics import estimate_lengths,proportional_retarget,slip_metrics,contact_root
from contact_refine import detect_contacts,reconstruct
import hashlib
lock=json.loads((R/'experiments/refinement/confirmation/locked_method.json').read_text())
for f,h in lock['sha256'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h
rows=[]
records=[r for r in json.loads((R/'experiments/refinement/confirmation/splits.json').read_text()) if r['split']=='final_test']
for r in records:
 d=np.load(R/'experiments/refinement/confirmation/results/cache/full'/f"{r['id']}.npz")
 src=source_rig(d['world']);lengths=estimate_lengths(src);p,_=proportional_retarget(filtered(src,CONFIGS['mean5']),lengths)
 _,_,original=contact_root(p,locked=False)
 for leave in [.4]:
  c=detect_contacts(p,leave=leave)
  for lock in [False,True]:
   world,root=reconstruct(p,c,lock=lock)
   drift=np.linalg.norm(world[:,1:]-world[:,PARENT[1:]],axis=-1)-lengths[1:]
   metrics=slip_metrics(world,c);orig=slip_metrics(world,original)
   a=angles(world,RIG_TRIPLES)
   rows.append(dict(id=r['id'],leave=leave,locked=lock,coverage=c.any(axis=1).mean(),**metrics,
     original_mask_slip=orig['slip_fraction'],bone_max_error=np.nanmax(np.abs(drift)),
     pose_displacement=np.nanmean(np.linalg.norm(world-p-root[:,None],axis=-1)),
     rig_variation=np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2))))
 print(r['id'],flush=True)
df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/confirmation/contact_per_sequence.csv',index=False)
summary=df.groupby(['leave','locked']).mean(numeric_only=True);summary.to_csv(R/'experiments/refinement/confirmation/contact_summary.csv');print(summary.to_string())
