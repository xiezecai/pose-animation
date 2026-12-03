"""Independent arithmetic and provenance checks of deliverable results."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];V=R/'experiments/refinement';sys.path[:0]=[str(R/'src'),str(V/'src')]
report={};mp=[11,13,15,12,14,16,23,25,27,24,26,28];gt=[2,4,6,1,3,5,8,10,12,7,9,11]
for folder in [V,V/'confirmation']:
 lock=json.loads((folder/'locked_method.json').read_text())
 for f,h in lock['sha256'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
report['locked_hashes']='passed'
sets=[{x['id'] for x in json.loads(f.read_text())} for f in [R/'data/manifest.json',R/'experiments/baselines/splits.json',V/'splits.json',V/'confirmation/splits.json']]
assert not sets[2]&(sets[0]|sets[1]);assert not sets[3]&set.union(*sets[:3])
report['independent_splits']=[len(s) for s in sets]
df=pd.read_csv(V/'results/final/per_sequence.csv',dtype={'id':str});errors=[]
for record in json.loads((V/'splits.json').read_text()):
 sid=record['id'];d=np.load(V/'results/cache/full'/f'{sid}.npz');box=d['bbox'].astype(float)
 scale=np.sqrt((box[:,2]-box[:,0])**2+(box[:,3]-box[:,1])**2)
 for name in ['raw','mean5','cgtr']:
  p=np.load(V/'results/final/animations'/f'{sid}_{name}.npz')['xy'][:,mp]
  mask=d['visible'][:,gt].astype(bool)&np.isfinite(p).all(axis=-1)&(scale>0)[:,None]
  error=np.linalg.norm(p-d['gt'][:,gt],axis=-1)/np.where(scale>0,scale,np.nan)[:,None]
  nme=error[mask].mean();stored=df[(df.id==sid)&(df.method==name)].iloc[0].nme
  errors.append(abs(nme-stored));assert abs(nme-stored)<1e-12
report['penn_nme_recomputed_rows']=len(errors);report['penn_max_error']=max(errors)
summary=pd.read_csv(V/'results/final/summary.csv').set_index('method')
for metric in ['nme','pck05','rig_variation']:
 assert np.allclose(df.groupby('method')[metric].mean(),summary[metric])
three=pd.read_csv(V/'results/mpi3dhp_final_test.csv');gti=[5,6,7,2,3,4,11,12,13,8,9,10]
for sid in ['TS2','TS3','TS4','TS6']:
 d=np.load(V/f'results/mpi3dhp/{sid}.npz');p=d['world']*1000;p=p[:,mp]-p[:,[23,24]].mean(axis=1)[:,None]
 g=d['gt3'][:,gti]-d['gt3'][:,14,None];mask=d['valid'].astype(bool)&np.isfinite(p).all(axis=(1,2))
 err=np.sqrt(((p-g)**2).sum(axis=-1))[mask].mean();row=three[(three.subject==sid)&(three.method=='raw')].iloc[0]
 assert abs(err-row.mpjpe_mm)<1e-8
 adj=mask[:-1]&mask[1:]&(np.diff(d['frames'])==1)
 assert adj.sum()==row.velocity_pairs
 if adj.any():assert abs(np.linalg.norm(np.diff(p,axis=0)-np.diff(g,axis=0),axis=-1)[adj].mean()-row.mpjve_mm_per_frame)<1e-8
report['mpi_raw_recomputed_subjects']=4
contact=pd.read_csv(V/'confirmation/contact_per_sequence.csv')
for sid,group in contact.groupby('id'):
 assert group.coverage.nunique()==1 and group.contact_pairs.nunique()==1
assert contact.bone_max_error.max()<1e-10
report['contact_shared_masks_and_lengths']='passed'
lat=json.loads((V/'results/display_latency_streaming.json').read_text());times=[x['latency_ms'] for x in lat['samples']]
assert np.isclose(np.median(times),lat['latency_median_ms']);assert np.isclose(np.percentile(times,95),lat['latency_p95_ms'])
report['display_samples']=len(times)
(V/'results/independent_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
