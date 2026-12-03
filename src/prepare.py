"""Extract official archive and freeze a deterministic evaluation manifest."""
from pathlib import Path
import tarfile,json,hashlib
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[1]
CLASSES=['jumping_jacks','squat','tennis_serve','baseball_pitch']
def prepare():
    dest=ROOT/'data/Penn_Action'
    if not (dest/'labels').exists():
        archive=ROOT/'data/Penn_Action.complete.tar.gz'
        with tarfile.open(archive) as t: t.extractall(ROOT/'data',filter='data')
    labels=sorted(dest.glob('labels/*.mat'))
    if not labels: raise RuntimeError('Missing labels after extraction')
    records=[]
    for f in labels:
        m=loadmat(f,squeeze_me=True)
        action=str(m['action'])
        if action not in CLASSES: continue
        records.append(dict(id=f.stem,action=action,train=int(m['train']),nframes=int(m['nframes'])))
    selected=[]
    rng=np.random.default_rng(20261201)
    for action in CLASSES:
        for split,n in [('tune',3),('test',12)]:
            candidates=[r for r in records if r['action']==action and (r['train']==1)==(split=='tune')]
            if len(candidates)<n:raise RuntimeError(f'Insufficient sequences for {action}/{split}: {len(candidates)}')
            indices=sorted(rng.choice(len(candidates),n,replace=False).tolist())
            for i in indices:selected.append(dict(candidates[i],split=split))
    (ROOT/'data/manifest.json').write_text(json.dumps(selected,indent=2))
    preview=ROOT/'data/preview_manifest.json'
    if preview.exists():
        assert selected==json.loads(preview.read_text()),'Official and preview metadata disagree'
    if not selected or not any(r['split']=='test' for r in selected):
        raise RuntimeError('Empty experiment split')
    provenance={'manifest_sha256':hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest(),
        'selection':'Seeded sampling without replacement: 3 train and 12 test per class; seed 20261201; candidate IDs sorted lexicographically',
        'class_counts':{c:{s:sum(r['action']==c and r['split']==s for r in selected) for s in ['tune','test']} for c in CLASSES}}
    (ROOT/'data/selection_provenance.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps(selected,indent=2))
if __name__=='__main__':prepare()
