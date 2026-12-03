from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import source_rig,retarget,angles,MP
from evaluate import RIG_TRIPLES,accuracy
from confirm import filtered,CONFIGS
from refine import cgtr_stable
rows=[]
for r in json.loads((R/'experiments/baselines/splits.json').read_text()):
 if r['split']!='validation':continue
 d=np.load(R/'experiments/baselines/results/cache/full'/f"{r['id']}.npz");source=source_rig(d['world']);v=d['visibility'];rv=np.column_stack([np.minimum(v[:,23],v[:,24]),np.minimum(v[:,11],v[:,12]),np.minimum(v[:,7],v[:,8]),v[:,MP]])
 for name,config in [('mean5',None),('gaussian5',None),('cgtr',dict(sigma=4.,power=2.,protect=1.,history=3)),('no_protection',dict(sigma=4.,power=2.,protect=0.,history=3)),('no_confidence',dict(sigma=4.,power=0.,protect=1.,history=3)),('soft_confidence',dict(sigma=4.,power=.5,protect=1.,history=3)),('soft_history',dict(sigma=4.,power=.5,protect=1.,history=8))]:
  if config is None:world=filtered(source,CONFIGS[name]);xy=filtered(d['xy'],CONFIGS[name])
  else:world=cgtr_stable(source,rv,**config);xy=cgtr_stable(d['xy'],v,**config)
  rig,q=retarget(world,True);a=angles(rig,RIG_TRIPLES)
  rows.append(dict(id=r['id'],method=name,**accuracy(d,xy),rig_variation=np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2))))
 print(r['id'],flush=True)
df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/results/confirm_development.csv',index=False);print(df.groupby('method')[['nme','rig_variation']].mean().to_string())
