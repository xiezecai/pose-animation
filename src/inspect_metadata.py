from pathlib import Path
import json
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[1]
files=sorted((ROOT/'data/mirror_metadata/labels').glob('*.mat'))
classes=['jumping_jacks','squat','tennis_serve','baseball_pitch']
rows=[]
for f in files:
    d=loadmat(f,squeeze_me=True)
    if str(d['action']) in classes:
        rows.append({'id':f.stem,'action':str(d['action']),'train':int(d['train']),'nframes':int(d['nframes'])})
print('Labels',len(files),'split values',sorted(set(r['train'] for r in rows)))
for c in classes:
    for split,n in [(1,3),(-1,12)]:
        a=[r for r in rows if r['action']==c and r['train']==split]
        print(c,split,'available',len(a),'selected',a[:n])
print('Example',loadmat(files[0],squeeze_me=True).keys())
