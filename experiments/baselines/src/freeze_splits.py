"""Freeze baseline validation and untouched final IDs before new model experiments."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/baselines'
old=json.loads((ROOT/'data/manifest.json').read_text());used={r['id'] for r in old}
classes=['jumping_jacks','squat','tennis_serve','baseball_pitch'];records=[]
for p in sorted((ROOT/'data/Penn_Action/labels').glob('*.mat')):
    m=loadmat(p,squeeze_me=True);action=str(m['action'])
    if action not in classes or p.stem in used:continue
    records.append(dict(id=p.stem,action=action,train=int(m['train']),nframes=int(m['nframes'])))
rng=np.random.default_rng(20261202);selected=[]
for action in classes:
    for split,train,n in [('validation',1,8),('final_test',-1,24)]:
        eligible=[r for r in records if r['action']==action and r['train']==train]
        for i in sorted(rng.choice(len(eligible),n,replace=False).tolist()):selected.append(dict(eligible[i],split=split))
assert len({r['id'] for r in selected})==128
target=BASELINES/'splits.json';encoded=json.dumps(selected,indent=2)
if target.exists():assert target.read_text()==encoded,'Existing frozen split changed'
else:target.write_text(encoded)
summary={split:{'clips':sum(r['split']==split for r in selected),'frames':sum(r['nframes'] for r in selected if r['split']==split)} for split in ['validation','final_test']}
summary['sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
summary['development_evidence']='Original 60 clips; original test set is no longer confirmatory evidence for the baseline comparison.'
(BASELINES/'split_provenance.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
