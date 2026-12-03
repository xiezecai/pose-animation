"""Preview frozen sample selection from metadata; never runs pose inference."""
from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[1]
classes=['jumping_jacks','squat','tennis_serve','baseball_pitch'];rows=[]
for f in sorted((ROOT/'data/mirror_metadata/labels').glob('*.mat')):
    d=loadmat(f,squeeze_me=True)
    if str(d['action']) in classes:rows.append(dict(id=f.stem,action=str(d['action']),train=int(d['train']),nframes=int(d['nframes'])))
rng=np.random.default_rng(20261201);selected=[]
for action in classes:
    for split,n in [('tune',3),('test',12)]:
        candidates=[r for r in rows if r['action']==action and (r['train']==1)==(split=='tune')]
        for i in sorted(rng.choice(len(candidates),n,replace=False).tolist()):selected.append(dict(candidates[i],split=split))
(ROOT/'data/preview_manifest.json').write_text(json.dumps(selected,indent=2))
print('Preview only; official extraction will independently regenerate and verify this manifest.')
for split in ['tune','test']:
    r=[x for x in selected if x['split']==split]
    print(split,len(r),'sequences',sum(x['nframes'] for x in r),'frames')
