from pathlib import Path
import sys
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[2]
O=R/"paper/figures"
V=R/"experiments/refinement"
sys.path.insert(0,str(R/"src"))
from motion import MP,GT,angles
from evaluate import TRIPLES
ink="#203449";teal="#007C79";amber="#B76520";grey="#798A9D"
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"axes.edgecolor":"#ADBAC6","text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"xtick.labelsize":7,"ytick.labelsize":7,"axes.titleweight":"bold","axes.titlesize":9,"legend.fontsize":7,"legend.frameon":False,"axes.axisbelow":True})
def save(fig,n):
 fig.savefig(O/(n+".pdf"),bbox_inches="tight",pad_inches=.045,dpi=300)
 plt.close(fig)
def panel(a,t):
 a.set_title(t,loc="left",pad=7);a.grid(axis="y",color="#DFE6EB",lw=.55)
ci=pd.read_csv(V/"results/final/paired_intervals.csv")
fig,grid=plt.subplots(2,2,figsize=(7.05,3.48),layout="constrained",gridspec_kw={"height_ratios":[1,1.15]})
axs=grid[0]
for ax,key,fac,title,unit,digits,lim in zip(axs,["nme","rig_variation"],[100,1],["(a)  Keypoint localization","(b)  Target continuity"],["Δ NME (percentage points)","Δ angular variation (°/frame²)"],[5,3],[(-.03,.004),(-1.3,.15)]):
 ax.set(xlim=lim,ylim=(-.45,1.75),yticks=[0,1],yticklabels=["Box (5)","Gaussian (5)"],xlabel=unit)
 ax.axvline(0,color=grey,ls="--",lw=.9)
 for y,m in enumerate(["mean5","gaussian5"]):
  v,l,h=ci[(ci.metric==key)&(ci.baseline==m)].iloc[0][["delta","low","high"]].values*fac
  ax.errorbar(v,y,xerr=[[v-l],[h-v]],fmt="o" if l*h>0 else "s",mfc=teal if l*h>0 else "white",color=teal if l*h>0 else ink,capsize=3,lw=1.6,ms=5)
  ax.text(lim[0]+.025*(lim[1]-lim[0]),y+.22,f"{v:.{digits}f}  [{l:.{digits}f}, {h:.{digits}f}]".replace("-","−"),fontsize=7.2)
 panel(ax,title)
d=pd.read_csv(V/"results/final/per_sequence.csv",dtype={"id":str})
paired=pd.DataFrame(index=d.drop_duplicates("id").set_index(["action","id"]).index)
for ax,key,fac,title,unit in zip(grid[1],["nme","rig_variation"],[100,1],["(c)  Localization by clip","(d)  Continuity by clip"],["Δ NME vs. Box (5) (pp)","Δ variation vs. Box (5) (°/frame²)"]):
 v=d.pivot(index=["action","id"],columns="method",values=key)
 paired[key]=fac*(v.cgtr-v.mean5)
 ax.axvline(0,color=grey,ls="--",lw=.9)
 groups=paired.groupby(level="action",sort=False)
 for i,(act,g) in enumerate(groups):
  x=g[key].to_numpy()
  assert len(x)==16 and np.isfinite(x).all()
  print(act,key,(x<0).sum(),x.mean())
  # Pack dots vertically so nearby effects stay visible without shifting the measured values.
  y=np.zeros_like(x)
  occupied=[(x.mean(),0)]
  for j in np.argsort(abs(x-x.mean())):
   offsets=np.arange(-.33,.34,.015)
   separation=np.min([((x[j]-u)*180/np.ptp(paired[key])/3.7)**2+((offsets-v)*21/3.7)**2 for u,v in occupied],axis=0)
   k=np.argmax(np.minimum(1,separation)-.08*abs(offsets))
   y[j]=offsets[k]
   occupied.append((x[j],y[j]))
  y+=i
  for take,color,mark in [(x<0,teal,"o"),(x>=0,amber,"^")]:
   ax.scatter(x[take],y[take],s=10,c=color,marker=mark,alpha=.82,lw=.3,edgecolors="white",zorder=3)
  ax.scatter(x.mean(),i,marker="D",s=21,c=ink,edgecolors="white",lw=.65,zorder=4)
 ax.set_yticks(range(4),[k.replace("_"," ").capitalize() for k in groups.groups])
 ax.set(ylim=(3.5,-.5),xlabel=unit)
 ax.locator_params(axis="x",nbins=6)
 panel(ax,title)
print("both", (paired<0).all(axis=1).sum())
paired.rename(columns={"nme":"delta_nme_pp","rig_variation":"delta_variation_deg_per_frame2"}).to_csv(V/"results/final/paired_clips.csv")
fig.savefig(R/"docs/assets/effects.png",bbox_inches="tight",pad_inches=.045,dpi=220)
save(fig,"effects")
fig,axs=plt.subplots(1,3,figsize=(7.05,2.05),layout="constrained")

sens=pd.read_csv(V/"results/sensitivity_final_summary.csv")
ax=axs[0];ax.plot(sens.sigma,sens.nme*100,"o-",color=teal,ms=3);ax.set_xscale("log");ax.axvline(4,color=grey,lw=.8,ls="--");ax.text(4.6,4.013,"σ = 4",fontsize=7);ax.set_xticks(sens.sigma,[str(int(x)) for x in sens.sigma]);ax.set(xlabel="Kernel width σ (frames)",ylabel="Development NME (%)");panel(ax,"(a)  Kernel width")
ev=pd.read_csv(V/"confirmation/event_summary.csv")
for ax,key,scale,unit,title in zip(axs[1:],["nme","rig_variation"],[100,1],["Confirmation NME (%)","Variation (°/frame²)"],["(b)  Position error","(c)  Angular variation"]):
 for m,lab,col,sty in [("box5","Box (5)",ink,"s--"),("cgtr","CGTR",teal,"o-"),("event_0.4_1","CGTR + guard",amber,"^:")]:
  d=ev[ev.method==m];ax.plot(d.duration,d[key]*scale,sty,ms=3,color=col,label=lab)
 ax.set(xlabel="Corruption (frames)",ylabel=unit,xticks=[0,1,3,7]);panel(ax,title)
axs[1].legend(loc="upper left",frameon=False,fontsize=6.8,labelspacing=.23,borderaxespad=.2)
save(fig,"support")

fig,axs=plt.subplots(2,2,figsize=(7.05,2.60),gridspec_kw={"height_ratios":[3,1]},sharex="col")
fig.subplots_adjust(left=.095,right=.985,bottom=.17,top=.79,hspace=.15,wspace=.21)
diffs=[]
for col,sid in enumerate(["2143","0149"]):
 a=axs[0,col];b=axs[1,col]
 d=np.load(V/f"results/cache/full/{sid}.npz");g=d["gt"][:,GT].astype(float);g[~d["visible"][:,GT].astype(bool)]=np.nan
 traces=[]
 for m in ["raw","mean5","cgtr"]:
  pts=np.load(V/f"results/final/animations/{sid}_{m}.npz")["xy"][:,MP]
  traces.append(angles(pts,TRIPLES)[:,1])
 x=np.arange(len(g))+1
 for y,lab,c,ls,w in zip(traces+[angles(g,TRIPLES)[:,1]],["Raw","Box (5)","CGTR","Annotation"],[grey,amber,teal,ink],["-","--","-",":"],[.75,1.6,1.1,1.4]):a.plot(x,y,label=lab,color=c,ls=ls,lw=w)
 panel(a,["(a)  Tennis serve","(b)  Baseball pitch"][col]);a.set(ylim=(-5,190),yticks=[0,60,120,180],xlim=(1,len(g)))
 diff=traces[2]-traces[1];diffs.append(np.nanmax(abs(diff)));b.axhline(0,lw=.65,color=grey);b.plot(x,diff,color=teal,lw=1);b.set_xlabel("Source frame",labelpad=1)
for b in axs[1]:b.set_ylim(-max(diffs)*1.08,max(diffs)*1.08)
axs[0,0].set_ylabel("Elbow angle (°)");axs[1,0].set_ylabel("Δ (°)")
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,loc="upper center",bbox_to_anchor=(.52,1.015))
save(fig,"fast")
fig,axs=plt.subplots(1,2,figsize=(7.05,2.24),layout="constrained")
bone=pd.read_csv(V/"results/bone_truth.csv")
a,b=axs
for k,(m,lab,c,mk) in enumerate([("fixed","Fixed",ink,"o"),("calibrated","Calibrated",teal,"s"),("framewise","Framewise",amber,"^")]):
 d=bone[bone.method==m];a.plot(np.arange(4)+(k-1)*.13,d.relative_error_percent,mk,color=c,label=lab,ms=5)
a.set(xticks=range(4),xticklabels=bone.subject.unique(),ylabel="Limb length error (%)",ylim=(0,25),xlim=(-.45,3.45))
a.legend(ncol=3,loc="upper center",columnspacing=.7,handletextpad=.2)
panel(a,"(a)  Error against 3D reference")
ct=pd.read_csv(V/"confirmation/contact_per_sequence.csv")
for i,key in enumerate(["slip_fraction","original_mask_slip"]):
 vals=ct.pivot(index="id",columns="locked",values=key).dropna().values*100
 print(key,len(vals),vals.mean(0))
 x=np.array([0,.6])+i*1.45
 for y in vals:b.plot(x,y,color="#BDCBD4",alpha=.72,lw=.65,marker=".",ms=3)
 y=vals.mean(0);b.plot(x,y,color=ink,lw=1.7)
 for j,c in enumerate([ink,teal]):
  b.scatter(x[j],y[j],s=29,color=c,zorder=5)
  b.annotate(f"{y[j]:.1f}%",(x[j],y[j]),xytext=(-3 if not j else 3,5),textcoords="offset points",ha="right" if not j else "left",color=c,weight="bold",fontsize=7,bbox=dict(facecolor="white",edgecolor="none",pad=.3))
b.set(xticks=[0,.6,1.45,2.05],xticklabels=["Root","+ IK","Root","+ IK"],ylabel="Stance transitions with slip (%)",ylim=(-5,125),yticks=[0,25,50,75,100],xlim=(-.47,2.52))
for x,t in zip([.3,1.75],["Hysteretic mask","Original mask"]):b.text(x,111,t,ha="center",fontsize=7.3)
panel(b,"(b)  Foot slip by clip and mean")
save(fig,"geometry")
