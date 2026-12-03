"""Recompute final errors directly and validate frozen split/config identities."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/baselines';sys.path.insert(0,str(ROOT/'src'))
from confirm import CONFIGS,filtered
from motion import MP,GT
lock=json.loads((BASELINES/'locked_method.json').read_text());assert lock['configs']==CONFIGS
assert lock['split_sha256']==hashlib.sha256((BASELINES/'splits.json').read_bytes()).hexdigest()
records=[r for r in json.loads((BASELINES/'splits.json').read_text()) if r['split']=='final_test']
df=pd.read_csv(BASELINES/'results/final_test/per_sequence.csv',dtype={'id':str});assert len(df)==96*len(CONFIGS)
invalid={};total=0
for r in records:
    d=np.load(BASELINES/'results/cache/full'/f"{r['id']}.npz");total+=len(d['xy'])
    b=d['bbox'].astype(float);sc=np.hypot(b[:,2]-b[:,0],b[:,3]-b[:,1]);valid=d['visible'][:,GT].astype(bool)&(sc>0)[:,None]
    if np.any(sc<=0):invalid[r['id']]=int(np.sum(sc<=0))
    for name,c in CONFIGS.items():
        p=filtered(d['xy']/float(d['image_scale']),c)*float(d['image_scale'])
        error=np.linalg.norm(p[:,MP]-d['gt'][:,GT],axis=-1)/np.where(sc>0,sc,np.nan)[:,None]
        use=valid&np.isfinite(p[:,MP]).all(axis=-1);row=df[(df.id==r['id'])&(df.method==name)].iloc[0]
        assert np.isclose(row.nme,np.mean(error[use]),equal_nan=True),(r['id'],name)
        assert np.isclose(row.pck05,np.sum(use&(error<.05))/valid.sum())
        assert np.isclose(row.coverage,use.sum()/valid.sum())
        assert row.bone_error<1e-10
        if name=='complete':assert row.violation==0
result={'status':'passed','clips':len(records),'frames':total,'rows':len(df),'invalid_box_frames':invalid,'split_and_configs_match_lock':True,'recomputed':'all NME/PCK/coverage from cached input and frozen methods','bone_and_constraint_checks':'all rows passed'}
(BASELINES/'results/final_test/audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
