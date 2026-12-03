from pathlib import Path
import json,hashlib
import numpy as np
from scipy.io import loadmat
R=Path(__file__).resolve().parents[3];V=R/'experiments/refinement'
used={r['id'] for f in [R/'data/manifest.json',R/'experiments/baselines/splits.json'] for r in json.loads(f.read_text())}
actions=['jumping_jacks','squat','tennis_serve','baseball_pitch'];rng=np.random.default_rng(20261203);records=[]
for action in actions:
    candidates=[]
    for file in sorted((R/'data/Penn_Action/labels').glob('*.mat')):
        if file.stem in used:continue
        d=loadmat(file,squeeze_me=True)
        if str(d['action'])==action and int(d['train'])==-1:
            candidates.append(dict(id=file.stem,action=action,nframes=int(d['nframes']),split='final_test'))
    assert len(candidates)>=16,(action,len(candidates))
    records.extend(candidates[i] for i in rng.choice(len(candidates),16,replace=False))
path=V/'splits.json';assert not path.exists(),'Never overwrite a frozen final split'
path.write_text(json.dumps(records,indent=2));(V/'split_provenance.json').write_text(json.dumps({'seed':20261203,'excluded_prior_clips':len(used),'clips':len(records),'frames':sum(r['nframes'] for r in records),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()},indent=2))
print((V/'split_provenance.json').read_text())
