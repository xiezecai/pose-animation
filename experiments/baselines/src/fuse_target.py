"""Keep reliable single-pose tracking; rescue target switches from multi-pose proposals."""
from pathlib import Path
import json,numpy as np,argparse
from associate import box,score
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/baselines'
p=argparse.ArgumentParser();p.add_argument('--split',default='validation');p.add_argument('--threshold',type=float,default=.65);a=p.parse_args()
if a.split=='final_test' and not (BASELINES/'locked_method.json').exists():raise RuntimeError('Final test is locked')
ids=[r['id'] for r in json.loads((BASELINES/'splits.json').read_text()) if r['split']==a.split]
mode='fusion_'+str(a.threshold).replace('.','p');out=BASELINES/'results/cache'/mode;out.mkdir(exist_ok=True)
for sid in ids:
    single=np.load(BASELINES/'results/cache/full'/f'{sid}.npz');multi=np.load(BASELINES/'results/candidates'/f'{sid}.npz')
    result={k:single[k].copy() for k in single.files};ref=single['initial_box'].copy();rescues=[]
    for t in range(len(single['xy'])):
        valid=np.isfinite(single['xy'][t]).all();s=score(box(single['xy'][t],single['visibility'][t]),ref) if valid else float('inf')
        candidates=np.flatnonzero(np.isfinite(multi['xy'][t,:,0,0]));k=-1
        if s>a.threshold and len(candidates):
            best=min(candidates,key=lambda j:score(box(multi['xy'][t,j],multi['visibility'][t,j]),ref))
            if score(box(multi['xy'][t,best],multi['visibility'][t,best]),ref)+.1<s:k=best
        if k>=0:
            for key in ['xy','world','visibility']:result[key][t]=multi[key][t,k]
        rescues.append(k)
        if np.isfinite(result['xy'][t]).all():
            b=box(result['xy'][t],result['visibility'][t])
            if score(b,ref)<.8:ref=.9*ref+.1*b
    result['rescue_candidate']=rescues
    # Offline all-candidate inference was actually run; do not claim lazy runtime.
    result['processing_ms']=single['processing_ms']+multi['processing_ms']
    np.savez_compressed(out/f'{sid}.npz',**result)
print('fused',mode,len(ids))
