"""Hysteretic contact detection and length-preserving two-bone foot locking."""
import numpy as np


def detect_contacts(p, fps=30., enter=.25, leave=.4, height=.08):
    feet=p[:,[11,14]];flags=np.zeros((len(p),2),bool)
    for t in range(1,len(p)):
        if not np.isfinite(feet[t-1:t+1]).all():continue
        speed=np.linalg.norm(feet[t]-feet[t-1],axis=-1)*fps
        low=feet[t,:,2]-np.min(feet[t,:,2])
        flags[t]=(speed<np.where(flags[t-1],leave,enter))&(low<np.where(flags[t-1],height*1.5,height))
    return flags


def solve_leg(hip,knee,foot,target):
    a=np.linalg.norm(knee-hip);b=np.linalg.norm(foot-knee)
    vector=target-hip;distance=np.linalg.norm(vector)
    if distance<1e-9 or min(a,b)<1e-9:return knee,foot
    direction=vector/distance
    # Match configured 155-degree maximum flexion; prevent singular extension.
    minimum=np.sqrt(a*a+b*b+2*a*b*np.cos(np.deg2rad(155)))
    distance=np.clip(distance,max(minimum,abs(a-b)+1e-6),a+b-1e-6)
    end=hip+direction*distance
    axial=(a*a-b*b+distance*distance)/(2*distance)
    transverse=knee-hip-direction*np.dot(knee-hip,direction)
    if np.linalg.norm(transverse)<1e-8:
        transverse=np.cross(direction,[1.,0.,0.])
        if np.linalg.norm(transverse)<1e-8:transverse=np.cross(direction,[0.,1.,0.])
    transverse/=np.linalg.norm(transverse)
    middle=hip+axial*direction+np.sqrt(max(0,a*a-axial*axial))*transverse
    return middle,end


def reconstruct(p,contacts,lock=True,release_frames=3):
    root=np.zeros((len(p),3));world=p.copy();anchors=np.full((2,3),np.nan)
    velocity=np.zeros(3);residual=np.zeros((2,3));release=np.zeros(2,int)
    for t in range(len(p)):
        if not np.isfinite(p[t]).all():
            if t:root[t]=root[t-1]
            anchors[:]=np.nan;residual[:]=0;continue
        active=contacts[t]&contacts[t-1] if t else np.zeros(2,bool)
        if t:
            if active.any():velocity=-np.mean(p[t,[11,14]][active]-p[t-1,[11,14]][active],axis=0)
            root[t]=root[t-1]+velocity
        world[t]=p[t]+root[t]
        for k,(hip,knee,foot) in enumerate([(9,10,11),(12,13,14)]):
            if contacts[t,k] and (not active[k] or not np.isfinite(anchors[k]).all()):
                anchors[k]=world[t,foot].copy()
            if not lock:continue
            if contacts[t,k]:
                target=anchors[k];release[k]=release_frames
            elif release[k]>0:
                release[k]-=1;target=world[t,foot]+residual[k]*release[k]/max(release_frames,1)
            else:continue
            old=world[t,foot].copy()
            world[t,knee],world[t,foot]=solve_leg(world[t,hip],world[t,knee],old,target)
            if contacts[t,k]:residual[k]=world[t,foot]-old
    return world,root
