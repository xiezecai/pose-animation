"""Repeated postprocessing benchmark, independent of inference and rendering."""
from pathlib import Path
import json,time
import numpy as np
from motion import source_rig,smooth,retarget
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'data/manifest.json').read_text())
params=json.loads((ROOT/'experiments/pilot/results/tuning.json').read_text())['selected']
seq=[r for r in manifest if r['split']=='test']
inputs=[source_rig(np.load(ROOT/'experiments/pilot/results/cache'/f"{r['id']}.npz")['world']) for r in seq]
records=[]
for name in ['raw','ema','one_euro','constrained']:
    method='one_euro' if name=='constrained' else name
    par=params.get(method,{})
    retarget(smooth(inputs[0],method,**par),name=='constrained')
    trials=[]
    for repeat in range(5):
        start=time.perf_counter()
        for source in inputs:retarget(smooth(source,method,**par),name=='constrained')
        trials.append((time.perf_counter()-start)*1000/sum(len(x) for x in inputs))
    records.append(dict(method=name,trials_ms_per_frame=trials,median_ms_per_frame=float(np.median(trials))))
(ROOT/'experiments/pilot/results/postprocess_benchmark.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
