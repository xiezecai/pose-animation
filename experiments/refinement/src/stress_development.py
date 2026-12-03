"""Predeclared synthetic corruption stress test on existing development clips.

Corruptions are applied to estimates, never labels. They simulate low-confidence
tracker errors, not real image occlusion. All methods receive identical inputs.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from evaluate import accuracy,TRIPLES
from motion import MP,angles
from confirm import filtered,CONFIGS
from refine import cgtr_stable
from refine_motion import refine_motion,guarded_refine

def main():
    rows=[]
    records=[r for r in json.loads((R/'experiments/baselines/splits.json').read_text()) if r['split']=='validation']
    protocol={'seed':20261204,'split':'baseline validation only','durations':[0,1,3,7],
              'offset_max_image_dimension':.08,'corrupt_confidence':.03,
              'selection':'one burst per clip at one-third duration, both wrists and ankles',
              'interpretation':'synthetic tracker corruption; not image occlusion'}
    (R/'experiments/refinement/stress_protocol.json').write_text(json.dumps(protocol,indent=2))
    for r in records:
        d=np.load(R/'experiments/baselines/results/cache/full'/f"{r['id']}.npz")
        scale=float(d['image_scale']); original=d['xy']/scale
        for duration in protocol['durations']:
            x=original.copy(); c=d['visibility'].copy(); start=len(x)//3
            rng=np.random.default_rng(protocol['seed']+int(r['id']))
            for j in [15,16,27,28]:
                offset=rng.normal(size=2);offset*=.08/np.linalg.norm(offset)
                x[start:start+duration,j]+=offset;c[start:start+duration,j]=.03
            preds=[('box5',filtered(x,CONFIGS['mean5'])),('gaussian5',filtered(x,CONFIGS['gaussian5'])),
                   ('frozen_cgtr',cgtr_stable(x,c,sigma=4,power=.5,protect=1,history=3)),
                   ('no_protection',cgtr_stable(x,c,sigma=4,power=.5,protect=0,history=3))]
            preds += [(f'motion_{k}',refine_motion(x,c,curvature=k)) for k in [.002,.01,.05]]
            preds += [(f'guard_{k}',guarded_refine(x,c,decay=k)) for k in [.0,.6,.9]]
            for name,p in preds:
                a=angles(p[:,MP],TRIPLES)
                rows.append(dict(id=r['id'],duration=duration,method=name,**accuracy(d,p*scale),
                    image_angle_variation=float(np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2))),
                    recovery_displacement=float(np.nanmean(np.linalg.norm(p[min(start+duration,len(p)-1),MP]-original[min(start+duration,len(p)-1),MP],axis=-1)))))
        print(r['id'],flush=True)
    df=pd.DataFrame(rows);df.to_csv(R/'experiments/refinement/results/stress_development.csv',index=False)
    summary=df.groupby(['duration','method'])[['nme','image_angle_variation','recovery_displacement']].mean()
    summary.to_csv(R/'experiments/refinement/results/stress_summary.csv');print(summary.to_string())
if __name__=='__main__':main()
