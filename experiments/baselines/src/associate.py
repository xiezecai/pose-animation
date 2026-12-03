"""Select identities from full-image candidates using only an initial target box."""
from pathlib import Path
import numpy as np,argparse
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/baselines'

def box(p,v):
    use=v>.4
    if use.sum()<5:use=np.ones(33,bool)
    return np.r_[np.min(p[use],axis=0),np.max(p[use],axis=0)]
def score(b,ref):
    center=(b[:2]+b[2:])/2;rc=(ref[:2]+ref[2:])/2
    span=max(np.linalg.norm(ref[2:]-ref[:2]),32)
    lo=np.maximum(b[:2],ref[:2]);hi=np.minimum(b[2:],ref[2:]);inter=np.prod(np.maximum(hi-lo,0))
    areas=np.prod(np.maximum(b[2:]-b[:2],1))+np.prod(np.maximum(ref[2:]-ref[:2],1))
    iou=inter/max(areas-inter,1)
    return np.linalg.norm(center-rc)/span+.5*(1-iou)
def associate(d,adaptive=True):
    n=len(d['xy']);chosen=np.full(n,-1,int);ref=d['initial_box'].copy();previous=None
    for t in range(n):
        candidates=np.flatnonzero(np.isfinite(d['xy'][t,:,0,0]))
        if not len(candidates):continue
        boxes={k:box(d['xy'][t,k],d['visibility'][t,k]) for k in candidates}
        k=min(candidates,key=lambda k:score(boxes[k],ref));chosen[t]=k
        if adaptive:ref=.25*ref+.75*boxes[k]
    result={key:d[key] for key in ['gt','visible','bbox','image_scale','processing_ms','initial_box']}
    for key,shape in [('xy',(33,2)),('world',(33,3)),('visibility',(33,))]:
        result[key]=np.full((n,*shape),np.nan)
        for t,k in enumerate(chosen):
            if k>=0:result[key][t]=d[key][t,k]
    result['selected_candidate']=chosen
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',default='validation');a=p.parse_args()
    import json
    ids=[r['id'] for r in json.loads((BASELINES/'splits.json').read_text()) if r['split']==a.split]
    for mode,adaptive in [('associated',True),('anchor',False)]:
        out=BASELINES/'results/cache'/mode;out.mkdir(parents=True,exist_ok=True)
        for sid in ids:np.savez_compressed(out/f'{sid}.npz',**associate(np.load(BASELINES/'results/candidates'/f'{sid}.npz'),adaptive))
    print('Associated',len(ids),'sequences; no post-initialization labels used')
