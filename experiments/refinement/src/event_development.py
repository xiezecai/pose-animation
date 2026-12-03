"""Event-guard development sweep; no final-test inputs."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from evaluate import accuracy,TRIPLES,RIG_TRIPLES
from motion import MP,angles,source_rig,retarget
from confirm import filtered,CONFIGS
from refine_motion import event_guard

rows=[]
for r in json.loads((R/'experiments/baselines/splits.json').read_text()):
 if r['split']!='validation':continue
 d=np.load(R/'experiments/baselines/results/cache/full'/f"{r['id']}.npz");scale=float(d['image_scale'])
 for duration in [0,1,3,7]:
  x=d['xy']/scale;c=d['visibility'].copy();world=d['world'].copy();start=len(x)//3
  rng=np.random.default_rng(20261204+int(r['id']))
  for j in [15,16,27,28]:
   offset=rng.normal(size=2);offset*=.08/np.linalg.norm(offset)
   x[start:start+duration,j]+=offset;c[start:start+duration,j]=.03
   world[start:start+duration,j]+=np.r_[offset,0]*2
  for name,drop,recovery in [('box5',0,0),('cgtr',0,0)]+[(f'event_{a}_{b}',a,b) for a in [.2,.4,.6] for b in [1,2,3]]:
   def run(z):
    if name=='box5':return filtered(z,CONFIGS['mean5'])
    return event_guard(z,c,drop=drop,recovery=recovery,enabled=name!='cgtr')
   p=run(x);rig,_=retarget(source_rig(run(world)),True)
   a=angles(p[:,MP],TRIPLES);ra=angles(rig,RIG_TRIPLES)
   rows.append(dict(id=r['id'],duration=duration,method=name,**accuracy(d,p*scale),
       image_variation=np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2)),
       rig_variation=np.sqrt(np.nanmean(np.diff(ra,n=2,axis=0)**2))))
 print(r['id'],flush=True)
df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/results/event_development.csv',index=False)
s=df.groupby(['duration','method'])[['nme','image_variation','rig_variation']].mean()
s.to_csv(R/'experiments/refinement/results/event_summary.csv');print(s.to_string())
