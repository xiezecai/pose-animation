"""Five-point width sensitivity at frozen confidence parameters, development only."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import MP,source_rig,retarget,angles
from evaluate import accuracy,RIG_TRIPLES
from refine import cgtr_stable
rows=[]
for r in json.loads((R/'experiments/baselines/splits.json').read_text()):
 if r['split']!='validation':continue
 d=np.load(R/'experiments/baselines/results/cache/full'/f"{r['id']}.npz");v=d['visibility'];src=source_rig(d['world'])
 rv=np.column_stack([np.minimum(v[:,23],v[:,24]),np.minimum(v[:,11],v[:,12]),np.minimum(v[:,7],v[:,8]),v[:,MP]])
 for sigma in [1.,2.,4.,10.,100.]:
  p=cgtr_stable(d['xy'],v,sigma=sigma,power=.5,protect=1,history=3)
  rig,_=retarget(cgtr_stable(src,rv,sigma=sigma,power=.5,protect=1,history=3),True)
  a=angles(rig,RIG_TRIPLES)
  rows.append(dict(id=r['id'],sigma=sigma,**accuracy(d,p),rig_variation=np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2))))
df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/results/sensitivity_final.csv',index=False)
df.groupby('sigma').mean(numeric_only=True).to_csv(R/'experiments/refinement/results/sensitivity_final_summary.csv')
print(df.groupby('sigma')[['nme','rig_variation']].mean().to_string())
