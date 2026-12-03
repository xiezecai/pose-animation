from pathlib import Path
import sys,json
import numpy as np
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'experiments/baselines/src')]
from motion import source_rig,MP
from refine import cgtr_stable
from kinematics import estimate_lengths,proportional_retarget,slip_metrics
from contact_refine import detect_contacts,reconstruct
# Predefined central segment of a standing/walking development activity.
sid='TS1_walking';d=np.load(R/f'experiments/refinement/results/mpi3dhp/{sid}.npz');x=source_rig(d['world']);v=d['visibility'];c=np.column_stack([np.minimum(v[:,23],v[:,24]),np.minimum(v[:,11],v[:,12]),np.minimum(v[:,7],v[:,8]),v[:,MP]])
params=json.loads((R/'experiments/refinement/locked_method.json').read_text())['parameters'];sm=cgtr_stable(x,c,**params);lengths=estimate_lengths(x);rig,q=proportional_retarget(sm,lengths)
contacts=detect_contacts(rig,leave=.4)
world,root=reconstruct(rig,contacts,lock=True)
local=world-root[:,None,:]
# Recompute rotations from corrected directions; original quaternions are stale.
rebuilt,q=proportional_retarget(local,lengths)
error=float(np.nanmax(np.abs(rebuilt-local)))
assert error<1e-8,error
rig=rebuilt
out=R/'experiments/refinement/output';out.mkdir(exist_ok=True)
ground_offset=-float(np.nanmin(world[:,[11,14],2]))
np.savez_compressed(out/'locomotion.npz',positions=world,local_positions=rig,root=root,local_quaternions=q,lengths=lengths,contacts=contacts,ground_offset=ground_offset)
print('Root displacement',np.linalg.norm(root[-1]-root[0]),'contact frames',contacts.any(axis=1).sum())
(R/'experiments/refinement/results/walking_contact.json').write_text(json.dumps(dict(source=sid,frames=len(rig),contact_frames=int(contacts.any(axis=1).sum()),quaternion_endpoint_error=error,root_displacement=float(np.linalg.norm(root[-1]-root[0])),**slip_metrics(world,contacts)),indent=2))
