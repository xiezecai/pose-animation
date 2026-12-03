from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from motion import PARENT, MP, GT, angles
from evaluate import TRIPLES
V = ROOT/"experiments/refinement"; O=ROOT/"paper/figures"
ink="#253648"; teal="#087E80"; amber="#B46A28"; grey="#89929F"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":9,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#AAB5BF","axes.linewidth":.6,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"pdf.fonttype":42})
def save(fig,name):
 fig.savefig(O/(name+".pdf"),bbox_inches="tight",pad_inches=.035,dpi=220);plt.close(fig)
def panel(ax,title):
 ax.set_title(title,loc="left",fontweight="bold",pad=7)
 ax.grid(axis="y",color="#E1E6E9",linewidth=.55);ax.set_axisbelow(True)
def canvas(n,height):
 return plt.subplots(1,n,figsize=(7.05,height),layout="constrained")
# Same-buffer evidence. Native units, paired intervals, and consistent baseline order.
ci=pd.read_csv(V/"results/final/paired_intervals.csv")
fig,axs=canvas(2,1.92)
for ax,metric,unit,factor,title in zip(axs,["nme","rig_variation"],["NME difference (percentage points)","Angular variation difference (deg/frame²)"],[100,1],["a   Keypoint localization","b   Target continuity"]):
 for i,m in enumerate(["gaussian5","mean5"]):
  row=ci[(ci.baseline==m)&(ci.metric==metric)].iloc[0];v,l,h=row[["delta","low","high"]].to_numpy()*factor
  ax.errorbar(v,1-i,xerr=[[v-l],[h-v]],fmt="o",capsize=3,lw=2,ms=5,color=[teal,ink][i])
 ax.axvline(0,color=grey,lw=1,ls="--");ax.set_yticks([1,0],["Gaussian (5)","Box (5)"]);ax.set_ylim(-.6,1.6);ax.set_xlabel(unit);panel(ax,title)
save(fig,"effects")
fig,axs=canvas(2,2.08)
for ax,sid,act in zip(axs,["2143","0149"],["a   Tennis serve","b   Baseball pitch"]):
 d=np.load(V/f"results/cache/full/{sid}.npz");g=d["gt"][:,GT].astype(float);g[~d["visible"][:,GT].astype(bool)]=np.nan
 for m,lab,col,sty,lw in [("raw","Raw",grey,"-",.85),("mean5","Box (5)",amber,"--",1.45),("cgtr","CGTR",teal,"-",1.35)]:
  a=np.load(V/f"results/final/animations/{sid}_{m}.npz");ax.plot(angles(a["xy"][:,MP],TRIPLES)[:,1],color=col,ls=sty,lw=lw,label=lab)
 ax.plot(angles(g,TRIPLES)[:,1],color=ink,ls=":",lw=1.5,label="Annotation");ax.set(xlabel="Source frame",ylabel="Elbow angle (°)",ylim=(-3,187));panel(ax,act)
axs[0].legend(ncol=4,loc="lower left",bbox_to_anchor=(0,1.12),frameon=False,handlelength=1.6,columnspacing=.9)
save(fig,"fast")
fig,axs=canvas(3,1.95)
sens=pd.read_csv(V/"results/sensitivity_final_summary.csv")
ax=axs[0];ax.plot(sens.sigma,sens.nme*100,"o-",color=teal,ms=3);ax.set_xscale("log");ax.set_xticks(sens.sigma,[str(int(x)) for x in sens.sigma]);ax.set(xlabel="Kernel width σ (frames)",ylabel="Development NME (%)");panel(ax,"a   Kernel width")
ev=pd.read_csv(V/"confirmation/event_summary.csv")
for ax,key,scale,unit,title in zip(axs[1:],["nme","rig_variation"],[100,1],["Confirmation NME (%)","Variation (deg/frame²)"],["b   Burst localization","c   Recovery cost"]):
 for m,lab,col,sty in [("box5","Box (5)",grey,"s--"),("event_0.4_1","Event guard",teal,"o-")]:
  d=ev[ev.method==m];ax.plot(d.duration,d[key]*scale,sty,ms=3,color=col,label=lab)
 ax.set(xlabel="Corruption (frames)",ylabel=unit,xticks=[0,1,3,7]);panel(ax,title)
axs[1].legend(frameon=False,fontsize=6)
save(fig,"support")
fig,axs=canvas(2,2.15);bone=pd.read_csv(V/"results/bone_truth.csv")
for m,lab,col,sty in [("fixed","Fixed",ink,"o"),("calibrated","Calibrated",teal,"s"),("framewise","Framewise",amber,"^")]:
 d=bone[bone.method==m];axs[0].plot(d.subject,d.relative_error_percent,sty,color=col,label=lab,ms=5)
axs[0].set_ylabel("Length error against 3D truth (%)");axs[0].set_ylim(0,25);axs[0].legend(ncol=3,fontsize=6,loc="lower center",frameon=False);panel(axs[0],"a   Subject proportions")
ct=pd.read_csv(V/"confirmation/contact_summary.csv")
for i,key in enumerate(["slip_fraction","original_mask_slip"]):
 y=ct[key].to_numpy()*100;axs[1].plot([i-.15,i+.15],y,color="#C3CCD2",lw=2)
 for k,col in enumerate([grey,teal]):axs[1].scatter(i+[-.15,.15][k],y[k],color=col,s=23);axs[1].annotate(f"{y[k]:.1f}",(i+[-.15,.15][k],y[k]),xytext=(0,6),textcoords="offset points",ha="center",fontsize=7)
axs[1].set(xticks=[0,1],xticklabels=["Hysteretic mask","Original mask"],ylim=(-4,65),xlim=(-.48,1.48),ylabel="Stance transitions with slip (%)");panel(axs[1],"b   Integration → foot correction")
save(fig,"geometry")

