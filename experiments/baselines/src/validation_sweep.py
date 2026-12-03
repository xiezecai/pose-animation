"""Evaluate filter candidates only on the new validation split."""
from pathlib import Path
import sys,json,itertools,argparse
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from motion import MP,GT,smooth,angles
from evaluate import accuracy,TRIPLES
from filters import predictive_euro,alpha_beta
BASELINES=ROOT/'experiments/baselines'
parser=argparse.ArgumentParser();parser.add_argument('--modes',nargs='+',default=['full','static','adaptive']);parser.add_argument('--output',default='validation');args=parser.parse_args()
records=[r for r in json.loads((BASELINES/'splits.json').read_text()) if r['split']=='validation']
configs=[('raw',{}),* [('ema',{'alpha':a}) for a in [.4,.6,.8]],
 *[('one_euro',{'mincutoff':c,'beta':b}) for c,b in itertools.product([1.,2.,4.],[1.,5.])],
 *[('predictive',{'mincutoff':c,'beta':b,'lead':l}) for c,b,l in itertools.product([1.,2.,4.],[1.,5.],[.5,1.,1.5])],
 *[('alpha_beta',{'alpha':a,'beta':b}) for a,b in itertools.product([.4,.6,.8],[.05,.15,.3])]]
rows=[]
for mode in args.modes:
    for r in records:
        path=BASELINES/'results/cache'/mode/f"{r['id']}.npz"
        if not path.exists():raise RuntimeError(f'Missing validation cache: {path}')
        d=np.load(path);scale=float(d['image_scale']);x=d['xy']/scale
        gt=d['gt'][:,GT].astype(float);gt[~d['visible'][:,GT].astype(bool)]=np.nan
        ga=angles(gt,TRIPLES)
        for idx,(method,params) in enumerate(configs):
            if method=='predictive':p=predictive_euro(x,**params)*scale
            elif method=='alpha_beta':p=alpha_beta(x,**params)*scale
            else:p=smooth(x,method,**params)*scale
            pa=angles(p[:,MP],TRIPLES)
            rows.append(dict(id=r['id'],action=r['action'],mode=mode,config=idx,method=method,
                params=json.dumps(params,sort_keys=True),**accuracy(d,p),
                angle_mae=float(np.nanmean(np.abs(pa-ga))),
                image_accel=float(np.sqrt(np.nanmean(np.diff(p[:,MP]/scale,n=2,axis=0)**2))),
                angle_accel=float(np.sqrt(np.nanmean(np.diff(pa,n=2,axis=0)**2)))))
        print('validation',mode,r['id'],flush=True)
df=pd.DataFrame(rows);df.to_csv(BASELINES/'results'/f'{args.output}_trials.csv',index=False)
summary=df.groupby(['mode','config','method','params']).mean(numeric_only=True).reset_index()
summary.to_csv(BASELINES/'results'/f'{args.output}_summary.csv',index=False)
for mode in args.modes:
    subset=summary[summary['mode']==mode]
    print(mode,subset.nsmallest(6,'nme')[['method','params','nme','pck05','angle_mae','image_accel']].to_string(index=False))
