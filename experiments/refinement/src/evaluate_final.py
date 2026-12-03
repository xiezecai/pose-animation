from pathlib import Path
import sys,json,time,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];V=R/'experiments/refinement';sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import source_rig,retarget,angles,MP,GT,PARENT,LENGTH
from evaluate import accuracy,RIG_TRIPLES,TRIPLES
from confirm import filtered,CONFIGS
from refine import cgtr_stable
lock=json.loads((V/'locked_method.json').read_text())
for name,h in lock['sha256'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h
params=lock['parameters'];rows=[];out=V/'results/final';out.mkdir(exist_ok=True);(out/'animations').mkdir(exist_ok=True)
for r in json.loads((V/'splits.json').read_text()):
 d=np.load(V/'results/cache/full'/f"{r['id']}.npz");src=source_rig(d['world']);v=d['visibility'];rv=np.column_stack([np.minimum(v[:,23],v[:,24]),np.minimum(v[:,11],v[:,12]),np.minimum(v[:,7],v[:,8]),v[:,MP]])
 gt=d['gt'][:,GT].astype(float);gt[~d['visible'][:,GT].astype(bool)]=np.nan;ga=angles(gt,TRIPLES)
 for name in ['raw','mean5','gaussian5','one_euro','cgtr','no_confidence','no_protection']:
  start=time.perf_counter()
  if name in CONFIGS:world=filtered(src,CONFIGS[name]);xy=filtered(d['xy'],CONFIGS[name])
  else:
   c=params.copy()
   if name=='no_confidence':c['power']=0
   if name=='no_protection':c['protect']=0
   world=cgtr_stable(src,rv,**c);xy=cgtr_stable(d['xy'],v,**c)
  rig,q=retarget(world,True);ms=(time.perf_counter()-start)*1000/len(src);a=angles(rig,RIG_TRIPLES);ia=angles(xy[:,MP],TRIPLES)
  rows.append(dict(id=r['id'],action=r['action'],method=name,**accuracy(d,xy),angle_mae=np.nanmean(np.abs(ia-ga)),rig_variation=np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2)),post_ms=ms,processing_ms=np.mean(d['processing_ms'][5:]),frames=len(src)))
  if name in ['raw','mean5','cgtr']:np.savez_compressed(out/'animations'/f"{r['id']}_{name}.npz",positions=rig,local_quaternions=q,xy=xy,source=world)
 print(r['id'],flush=True)
df=pd.DataFrame(rows);df.to_csv(out/'per_sequence.csv',index=False);s=df.groupby('method').mean(numeric_only=True);s.to_csv(out/'summary.csv');print(s[['nme','rig_variation']].to_string())
rng=np.random.default_rng(20261203);indices=rng.integers(0,64,(5000,64));cis=[]
for base in ['raw','mean5','gaussian5','no_confidence','no_protection']:
 for metric in ['nme','pck05','angle_mae','rig_variation']:
  pivot=df.pivot(index='id',columns='method',values=metric);delta=(pivot.cgtr-pivot[base]).to_numpy();samples=np.nanmean(delta[indices],axis=1)
  cis.append(dict(baseline=base,metric=metric,delta=np.nanmean(delta),low=np.quantile(samples,.025),high=np.quantile(samples,.975)))
pd.DataFrame(cis).to_csv(out/'paired_intervals.csv',index=False)
