"""Descriptive fast-action evaluation of frozen methods, no parameter selection."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import MP,GT,angles
from evaluate import TRIPLES
rows=[]
for r in json.loads((R/'experiments/refinement/splits.json').read_text()):
 if r['action'] not in ['tennis_serve','baseball_pitch']:continue
 sid=r['id'];d=np.load(R/'experiments/refinement/results/cache/full'/f'{sid}.npz')
 gt=d['gt'][:,GT].astype(float);gt[~d['visible'][:,GT].astype(bool)]=np.nan
 truth=angles(gt,TRIPLES)
 for method in ['raw','mean5','cgtr']:
  p=np.load(R/'experiments/refinement/results/final/animations'/f'{sid}_{method}.npz')['xy'];a=angles(p[:,MP],TRIPLES)
  for j in [0,1]:
   mask=np.isfinite(truth[:,j])&np.isfinite(a[:,j]);ids=np.flatnonzero(mask)
   if len(ids)<15:continue
   g=truth[mask,j];q=a[mask,j];amp=np.ptp(g)
   if amp<20:continue
   rows.append(dict(id=sid,action=r['action'],method=method,elbow=j,valid_frames=len(ids),
    amplitude_error_deg=abs(np.ptp(q)-amp),amplitude_loss_percent=100*(amp-np.ptp(q))/amp,
    peak_error_deg=abs(np.max(q)-np.max(g)),peak_time_error_frames=abs(int(ids[np.argmax(q)])-int(ids[np.argmax(g)])),
    angle_mae_deg=np.mean(np.abs(q-g))))
df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/results/fast_fidelity.csv',index=False)
# Average elbows within clip first, then equal weight for clips.
s=df.groupby(['id','action','method']).mean(numeric_only=True).groupby('method').mean(numeric_only=True)
s.to_csv(R/'experiments/refinement/results/fast_fidelity_summary.csv');print(s.to_string())
(R/'experiments/refinement/fast_fidelity_protocol.json').write_text(json.dumps({'scope':'descriptive analysis of frozen final methods',
 'selection':'all final tennis serve and baseball pitch clips; both elbows',
 'eligibility':'at least15 common finite frames and truth angular range at least20degrees',
 'timing':'absolute source-frame displacement of global maximum; no buffer subtraction',
 'amplitude_loss':'signed: negative means overshoot, not improvement'},indent=2))
