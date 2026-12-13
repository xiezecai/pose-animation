"""Figure 1: video-to-skeleton transfer and contact correction on distinct clips."""
from pathlib import Path
import argparse,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
R=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument("--data-root",type=Path,default=R/"data")
args=parser.parse_args()
sys.path[:0]=[str(R/"src"),str(R/"experiments/refinement/src")]
from motion import source_rig,MP,PARENT
from refine import cgtr_stable
from kinematics import estimate_lengths,proportional_retarget
from contact_refine import detect_contacts,reconstruct
V=R/"experiments/refinement"
teal="#087E80";red="#B34B48";ink="#253648";amber="#B46A28"
plt.rcParams.update({"font.size":7,"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6})
fig=plt.figure(figsize=(7.05,2.65))
fig.text(.005,.965,"(a) Tennis serve",weight="bold",fontsize=8.5)
fig.text(.60,.965,"(b) Walking · stance correction",weight="bold",fontsize=8.5)
# Three original samples, using the same fixed crop as the five-frame plate.
d=np.load(V/"results/cache/full/2143.npz")
poses=np.load(V/"results/final/animations/2143_cgtr.npz")["positions"]
original=np.round(np.linspace(0,len(poses)-1,7)[1:-1]).astype(int)
times=original[[0,2,4]]
points=d["xy"][original][:,MP];lo=np.nanmin(points,axis=(0,1));hi=np.nanmax(points,axis=(0,1));cx,cy=(lo+hi)/2;side=max(hi-lo)*1.16
for col,t in enumerate(times):
 x=.005+col*.19
 ax=fig.add_axes([x,.49,.18,.40])
 ax.imshow(plt.imread(args.data_root/f"Penn_Action/frames/2143/{t+1:06}.jpg"))
 xy=d["xy"][t,MP]
 for a,b in [(0,1),(1,2),(3,4),(4,5),(6,7),(7,8),(9,10),(10,11)]:
  ax.plot(xy[[a,b],0],xy[[a,b],1],color="#E2FFFF",lw=.8)
  ax.scatter(xy[[a,b],0],xy[[a,b],1],s=2,color=teal)
 ax.set_xlim(cx-side*.52,cx+side*.52);ax.set_ylim(cy+side*.52,cy-side*.52);ax.axis("off")
 ax.set_title(f"Frame {t+1}",fontsize=7,loc="left",pad=2)
 ax=fig.add_axes([x,.065,.18,.40]);p=poses[t];u=.91*p[:,0]+.41*p[:,1];z=p[:,2]
 for j in range(1,15):
  k=PARENT[j];color=teal if j in [3,4,5,9,10,11] else amber if j in [6,7,8,12,13,14] else ink
  ax.plot(u[[k,j]],z[[k,j]],color=color,lw=5 if j==1 else 2.8,solid_capstyle="round")
 ax.scatter(u,z,s=7,color=ink);ax.scatter(u[2],z[2],s=43,color=ink)
 ax.set(xlim=(-.79,.79),ylim=(-1,1.21),aspect="equal");ax.axis("off")
# Independent TS1 walking clip. Both paths use identical refined local poses.
d=np.load(V/"results/mpi3dhp/TS1_walking.npz")
x=source_rig(d["world"]);v=d["visibility"]
c=np.column_stack([np.minimum(v[:,23],v[:,24]),np.minimum(v[:,11],v[:,12]),np.minimum(v[:,7],v[:,8]),v[:,MP]])
rig,_=proportional_retarget(cgtr_stable(x,c,sigma=4,power=.5,protect=1,history=3),estimate_lengths(x))
flags=detect_contacts(rig);world,root=reconstruct(rig,flags,True)
runs=[]
for foot in range(2):
 ids=np.flatnonzero(flags[:,foot])
 for run in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
  if len(run)>1:runs.append((len(run),foot,run))
_,foot,run=max(runs,key=lambda a:a[0]);j=[11,14][foot];start,end=run[[0,-1]]
baseline=rig+root[start];offset=-world[start,j,2]
# The input photograph is the source frame of the solid (last) skeletons.
frame=int(d["frames"][end])
ax=fig.add_axes([.60,.48,.115,.40])
ax.imshow(plt.imread(args.data_root/f"mpi3dhp_subset/TS1/imageSequence/img_{frame:06d}.jpg"))
points=d["xy"][end];lo=np.nanmin(points,axis=0);hi=np.nanmax(points,axis=0)
center=(lo+hi)/2;side=max(hi-lo)*1.15
ax.set_xlim(center[0]-side*.38,center[0]+side*.38)
ax.set_ylim(center[1]+side*.55,center[1]-side*.55)
ax.axis("off");ax.set_title(f"Frame {frame}",fontsize=7.3,pad=2)
for col,p,title,color in [(0,baseline,"Fixed root",red),(1,world,"Corrected",teal)]:
 ax=fig.add_axes([.735+col*.135,.48,.115,.40])
 for t in np.unique(np.linspace(start,end,4).astype(int)):
  q=p[t];u=q[:,0]+.25*q[:,1];z=q[:,2]+offset
  for k in range(1,15):ax.plot(u[[PARENT[k],k]],z[[PARENT[k],k]],color=color,lw=1.6,alpha=.2 if t!=end else 1)
  if t==end:ax.scatter(u[2],z[2],s=23,color=color)
 q=p[end,j];ax.add_patch(Circle((q[0]+.25*q[1],q[2]+offset),.12,fill=False,color=color,lw=1))
 ax.axhline(0,color="#C5CED4",lw=.6);ax.set(xlim=(-.65,.65),ylim=(-.16,1.9),aspect="equal");ax.axis("off");ax.set_title(title,fontsize=7.3,pad=2,color=color)
ax=fig.add_axes([.675,.14,.305,.245])
for p,label,color in [(baseline,"Fixed root",red),(world,"Corrected",teal)]:
 displacement=np.linalg.norm(p[run,j]-p[start,j],axis=1)*1000
 ax.plot(run+1,displacement,color=color,lw=1.55,ls="--" if label=="Fixed root" else "-",label=label)
ax.set(xlabel="Segment frame",ylabel="Foot shift (10⁻³ units)",ylim=(-3,105),xticks=[2,4,6,8,10],yticks=[0,50,100])
ax.tick_params(labelsize=6,pad=1);ax.xaxis.label.set_size(7);ax.yaxis.label.set_size(7)
ax.grid(axis="y",lw=.4,color="#DFE5E8");ax.legend(loc="upper left",frameon=False,fontsize=7,handlelength=1.5,borderpad=.1,labelspacing=.15)

fig.savefig(R/"paper/figures/overview.pdf",bbox_inches="tight",pad_inches=.04,dpi=300)
fig.savefig(R/"docs/assets/overview.png",bbox_inches="tight",pad_inches=.04,dpi=200)
(R/"output/teaser_selection.txt").write_text(f"Left: Penn Action 2143 frames {(times+1).tolist()}. Right: independent TS1 walking clip, longest detected stance, segment frames {start+1}..{end+1}, ankle {j}, source image {frame} matches the solid final skeletons. Same CGTR local poses in both contact variants; fixed root aligned at contact onset.")
