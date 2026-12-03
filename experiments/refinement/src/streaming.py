"""Constant-memory positional streaming equivalent of the confirmed pipeline."""
from collections import deque
import numpy as np
from motion import source_rig,MP,retarget
from contact_refine import solve_leg

class Stream:
 def __init__(self):
  self.x=deque(maxlen=5);self.c=deque(maxlen=5);self.sm=None;self.t=0
  self.prev=None;self.flags=np.zeros(2,bool);self.root=np.zeros(3);self.velocity=np.zeros(3)
  self.anchors=np.full((2,3),np.nan);self.residual=np.zeros((2,3));self.release=np.zeros(2,int)
 def push(self,world,v):
  x=source_rig(world[None])[0]
  c=np.r_[min(v[23],v[24]),min(v[11],v[12]),min(v[7],v[8]),v[MP]]
  c=np.clip(c,.15,1);self.sm=c if self.sm is None else self.sm*2/3+c/3
  self.x.append(x);self.c.append(self.sm.copy());self.t+=1
  if self.t<3:return None
  z=np.array(self.x);c=np.array(self.c);center=len(z)-3
  if np.isfinite(z).all():
   w=np.exp(-.5*((np.arange(len(z))-center)/4)**2)[:,None]*c**.5
   base=z.mean(axis=0);estimate=(z*w[:,:,None]).sum(axis=0)/w.sum(axis=0)[:,None]
   x=base+c.mean(axis=0)[:,None]*(estimate-base)
  else:x=z[center]
  p=retarget(x[None],True)[0][0]
  flags=np.zeros(2,bool)
  if self.prev is not None and np.isfinite(p).all() and np.isfinite(self.prev).all():
   feet=p[[11,14]];speed=np.linalg.norm(feet-self.prev[[11,14]],axis=-1)*30
   low=feet[:,2]-feet[:,2].min()
   flags=(speed<np.where(self.flags,.4,.25))&(low<np.where(self.flags,.12,.08))
  active=flags&self.flags
  if not np.isfinite(p).all():
   self.anchors[:]=np.nan;self.residual[:]=0;self.prev=p;self.flags=flags;return p
  if self.prev is not None:
   if active.any():self.velocity=-(p[[11,14]][active]-self.prev[[11,14]][active]).mean(axis=0)
   self.root+=self.velocity
  y=p+self.root
  for k,(hip,knee,foot) in enumerate([(9,10,11),(12,13,14)]):
   if flags[k] and (not active[k] or not np.isfinite(self.anchors[k]).all()):self.anchors[k]=y[foot].copy()
   if flags[k]:target=self.anchors[k];self.release[k]=3
   elif self.release[k]>0:
    self.release[k]-=1;target=y[foot]+self.residual[k]*self.release[k]/3
   else:continue
   old=y[foot].copy();y[knee],y[foot]=solve_leg(y[hip],y[knee],old,target)
   if flags[k]:self.residual[k]=y[foot]-old
  self.prev=p;self.flags=flags;return y
