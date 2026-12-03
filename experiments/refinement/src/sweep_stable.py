from pathlib import Path
import sys,json,itertools
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments/baselines/src')]
from motion import MP,GT,angles
from evaluate import accuracy,TRIPLES
from confirm import filtered,CONFIGS
from refine import cgtr_stable as cgtr
OUT=ROOT/'experiments/refinement/results'
records=[r for r in json.loads((ROOT/'experiments/baselines/splits.json').read_text()) if r['split']=='validation']
configs=[dict(sigma=s,power=p,protect=g,history=h) for s,p,g,h in itertools.product([1.,2.,4.,10.,100.],[1.,2.],[0.,1.],[3,8])]
rows=[]
for r in records:
    d=np.load(ROOT/'experiments/baselines/results/cache/full'/f"{r['id']}.npz");scale=float(d['image_scale']);x=d['xy']/scale
    gt=d['gt'][:,GT].astype(float);gt[~d['visible'][:,GT].astype(bool)]=np.nan;ga=angles(gt,TRIPLES)
    preds=[(m,{},filtered(x,CONFIGS[m])) for m in ['raw','mean5','gaussian5']]
    preds += [(f'cgtr_{i}',c,cgtr(x,d['visibility'],**c)) for i,c in enumerate(configs)]
    for name,c,p in preds:
        a=angles(p[:,MP],TRIPLES)
        rows.append(dict(id=r['id'],method=name,params=json.dumps(c),**accuracy(d,p*scale),angle_mae=np.nanmean(np.abs(a-ga)),angle_variation=np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2))))
    print(r['id'],flush=True)
df=pd.DataFrame(rows);df.to_csv(OUT/'stable_development.csv',index=False)
s=df.groupby(['method','params']).mean(numeric_only=True).reset_index();s.to_csv(OUT/'stable_summary.csv',index=False)
print(s.nsmallest(12,'nme')[['method','params','nme','angle_variation']].to_string(index=False))
