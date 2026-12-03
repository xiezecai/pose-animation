"""Causal filtering and fixed-offset hierarchical retargeting."""
import numpy as np
from scipy.spatial.transform import Rotation

MP = np.array([11,13,15,12,14,16,23,25,27,24,26,28])
# Actual MAT ordering: odd zero-based limb indices are anatomical RIGHT.
# Verified using front/back image overlays; website side names are reversed.
GT = np.array([2,4,6,1,3,5,8,10,12,7,9,11])
NAMES = ['pelvis','chest','head','left_shoulder','left_elbow','left_wrist',
         'right_shoulder','right_elbow','right_wrist','left_hip','left_knee',
         'left_ankle','right_hip','right_knee','right_ankle']
PARENT = np.array([-1,0,1,1,3,4,1,6,7,0,9,10,0,12,13])
LENGTH = np.array([0,.48,.25,.20,.30,.26,.20,.30,.26,.13,.43,.43,.13,.43,.43])

def smooth(x, method='raw', alpha=.5, mincutoff=1., beta=.5, fps=30.):
    y = np.full_like(x, np.nan)
    prev = deriv = last = None
    for t, value in enumerate(x):
        if not np.isfinite(value).all():
            prev = deriv = last = None
            continue
        if prev is None:
            prev, last, deriv = value.copy(), value.copy(), np.zeros_like(value)
        elif method == 'ema':
            prev = alpha*value+(1-alpha)*prev
        elif method == 'one_euro':
            a_d = 1/(1+fps/(2*np.pi))
            deriv = a_d*((value-last)*fps)+(1-a_d)*deriv
            cutoff = mincutoff+beta*np.abs(deriv)
            a = 1/(1+fps/(2*np.pi*cutoff))
            prev = a*value+(1-a)*prev
        else:
            prev = value.copy()
        y[t] = prev
        last = value.copy()
    return y

def source_rig(world):
    # MediaPipe x-right/y-down/z-away -> x-right/y-forward/z-up.
    p = world[..., [0,2,1]].copy()
    p[...,1:] *= -1
    out = np.empty((len(p),15,3))
    out[:,0] = (p[:,23]+p[:,24])/2
    out[:,1] = (p[:,11]+p[:,12])/2
    out[:,2] = (p[:,7]+p[:,8])/2
    out[:,3:] = p[:,MP]
    return out-out[:,:1]

def unit(v):
    return v/max(np.linalg.norm(v),1e-9)

def frame_rotation(direction, previous=None):
    z = unit(direction)
    # Parallel-transport the preceding transverse axis to reduce arbitrary twist.
    ref = previous[:,0] if previous is not None else np.array([1.,0.,0.])
    x = ref-z*np.dot(ref,z)
    if np.linalg.norm(x)<1e-5:
        ref = np.array([0.,1.,0.])
        x = ref-z*np.dot(ref,z)
    x = unit(x)
    return np.stack([x,np.cross(z,x),z],axis=1)

def retarget(source, constrained=False):
    positions = np.full_like(source,np.nan)
    local_q = np.full((len(source),15,4),np.nan)
    previous = [None]*15
    for t,p in enumerate(source):
        if not np.isfinite(p).all():
            previous = [None]*15
            continue
        positions[t,0] = 0
        worlds = [np.eye(3)]*15
        local_q[t,0] = [0,0,0,1]
        for j in range(1,15):
            parent = PARENT[j]
            d = unit(p[j]-p[parent])
            if constrained and j in (5,8,11,14):
                incoming = unit(positions[t,parent]-positions[t,PARENT[parent]])
                theta = np.arccos(np.clip(np.dot(incoming,d),-1,1))
                cap = np.deg2rad(150 if j in (5,8) else 155)
                if theta > cap:
                    tangent = unit(d-incoming*np.dot(incoming,d))
                    if np.linalg.norm(tangent)<.5:
                        tangent = frame_rotation(incoming)[:,0]
                    d = np.cos(cap)*incoming+np.sin(cap)*tangent
            r = frame_rotation(d,previous[j])
            worlds[j] = r
            previous[j] = r
            q = Rotation.from_matrix(worlds[parent].T@r).as_quat()
            if t and np.isfinite(local_q[t-1,j]).all() and np.dot(q,local_q[t-1,j])<0:
                q=-q
            local_q[t,j] = q
            # FK: target offsets are (0,0,length) in each bone's local frame.
            positions[t,j] = positions[t,parent]+r@np.array([0.,0.,LENGTH[j]])
    return positions,local_q

def angles(p, triplets):
    result=[]
    for a,b,c in triplets:
        u=p[:,a]-p[:,b]; v=p[:,c]-p[:,b]
        cos=np.sum(u*v,axis=-1)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)+1e-12)
        result.append(np.degrees(np.arccos(np.clip(cos,-1,1))))
    return np.stack(result,axis=-1)

def fk(local_q):
    """Independent reconstruction used to verify exported local rotations."""
    result=np.zeros((len(local_q),15,3))
    for t,qs in enumerate(local_q):
        if not np.isfinite(qs).all(): result[t]=np.nan; continue
        rotations=[np.eye(3)]*15
        for j in range(1,15):
            rotations[j]=rotations[PARENT[j]]@Rotation.from_quat(qs[j]).as_matrix()
            result[t,j]=result[t,PARENT[j]]+rotations[j]@np.array([0,0,LENGTH[j]])
    return result
