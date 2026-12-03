from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from motion import PARENT,LENGTH
from refine import cgtr
from kinematics import proportional_retarget,estimate_lengths,contact_root,slip_metrics
rng=np.random.default_rng(12);x=rng.normal(size=(40,15,3));c=rng.uniform(.1,1,(40,15))
full=cgtr(x,c);prefix=cgtr(x[:25],c[:25]);assert np.allclose(full[:23],prefix[:23])
constant=np.broadcast_to(x[0],x.shape).copy();assert np.allclose(cgtr(constant,c),constant)
x[12]=np.nan;assert np.isnan(cgtr(x,c)[12]).all()
target=LENGTH*1.2;source=np.zeros((40,15,3))
for j in range(1,15):source[:,j]=source[:,PARENT[j]]+np.array([.02,.01,1])*target[j]
p,q=proportional_retarget(source,target,False)
assert np.allclose(np.linalg.norm(p[:,1:]-p[:,PARENT[1:]],axis=-1),target[1:])
# Known translating pelvis with two planted feet: local feet move oppositely.
p=np.zeros((60,15,3));trajectory=np.arange(60)*.003
p[:,11,0]=-trajectory;p[:,14,0]=-trajectory+.2;p[:,[11,14],2]=-1
w,root,contact=contact_root(p,speed_threshold=.2)
assert np.allclose(root[:,0],trajectory)
assert slip_metrics(w,contact)['slip_fraction']==0
assert slip_metrics(p,contact)['slip_fraction']>.9
print('PASS: bounded lookahead, constants, missing observations, adaptive lengths, known-root integration and slip measurement')
