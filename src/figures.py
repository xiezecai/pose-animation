"""Shared character drawing helper for the original demonstration scripts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch
import cv2,imageio.v2 as imageio
from motion import PARENT,LENGTH,MP,GT,angles
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper/figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
COLORS={'raw':'#939ba8','ema':'#e2aa44','one_euro':'#2c82b5','constrained':'#249585'}
LABELS={'raw':'Raw','ema':'EMA','one_euro':'One Euro','constrained':'Constrained'}

def robot(ax,p,title):
    ax.set_title(title,pad=0,fontweight='bold')
    ax.set_xlim(-.9,.9);ax.set_ylim(-.8,.8);ax.set_zlim(-1,1)
    ax.set_box_aspect((1.8,1.6,2));ax.view_init(12,-75);ax.set_axis_off()
    if not np.isfinite(p).all():
        ax.text(0,0,0,'No detection');return
    # Actual 3-D solid limb surfaces, not projected stick figures.
    theta=np.linspace(0,2*np.pi,10);v=np.linspace(0,1,5)
    for j in range(1,15):
        a=p[PARENT[j]];b=p[j];z=(b-a)/np.linalg.norm(b-a)
        ref=np.array([0.,0.,1.]) if abs(z[2])<.9 else np.array([1.,0.,0.])
        x=np.cross(z,ref);x/=np.linalg.norm(x);y=np.cross(z,x)
        radius=.065 if j in [4,7,10,13] else .045
        if j==1:radius=.14
        mesh=a[None,None,:]+v[:,None,None]*(b-a)+radius*(np.cos(theta)[None,:,None]*x+np.sin(theta)[None,:,None]*y)
        color='#e89249' if j in [6,7,8,12,13,14] else '#308dad'
        ax.plot_surface(mesh[:,:,0],mesh[:,:,1],mesh[:,:,2],color=color,shade=True,linewidth=0)
    u=np.linspace(0,2*np.pi,16);v=np.linspace(0,np.pi,9)
    h=p[2]+np.array([0,0,.04]);r=.11
    ax.plot_surface(h[0]+r*np.outer(np.cos(u),np.sin(v)),h[1]+r*np.outer(np.sin(u),np.sin(v)),h[2]+r*np.outer(np.ones_like(u),np.cos(v)),color='#308dad',linewidth=0)
    ax.scatter(*p.T,s=14,color='#27394a',depthshade=True)
