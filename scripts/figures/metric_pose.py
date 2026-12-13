"""Orthographic projections of the same metric joints used for MPJPE."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "experiments/refinement/src"))
from refine import cgtr_stable

mp = [11,13,15,12,14,16,23,25,27,24,26,28]
gt = [5,6,7,2,3,4,11,12,13,8,9,10]
chains = [[2,1,0,3,4,5],[8,7,6,9,10,11],[0,6],[3,9]]
plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig, axes = plt.subplots(1,4,figsize=(7.05,2.64),layout=None)
for pair, subject in enumerate(["TS2","TS6"]):
    d = np.load(root/f"experiments/refinement/results/mpi3dhp/{subject}.npz")
    world = d["world"] * 1000
    world -= world[:,[23,24]].mean(axis=1)[:,None]
    refined = cgtr_stable(world,d["visibility"],sigma=4,power=.5,protect=1,history=3)
    t = np.flatnonzero(d["valid"])[0]
    prediction = refined[t,mp]
    truth = d["gt3"][t,gt] - d["gt3"][t,14]
    error = np.linalg.norm(truth-prediction,axis=1).mean()
    for view, dim in enumerate([0,2]):
        ax = axes[2*pair+view]
        for coords,label,color,style in [(truth,"3D reference","#253648","--"),(prediction,"CGTR","#087E80","-")]:
            for i,chain in enumerate(chains):
                ax.plot(coords[chain,dim],-coords[chain,1],ls=style,color=color,lw=1.25,label=label if i==0 else None)
            ax.scatter(coords[:,dim],-coords[:,1],s=8,color=color,marker="o" if label=="CGTR" else "s")
        ax.set(xlim=(-970,970),ylim=(-1220,875),aspect="equal",xlabel=["Camera x (mm)","Depth z (mm)"][view],xticks=[-600,0,600],yticks=[-800,-400,0,400,800])
        if pair==0 and view==0: ax.set_ylabel("Height relative to pelvis (mm)")
        else: ax.tick_params(labelleft=False)
        ax.grid(color="#e2e7ea",lw=.45)
        for a,b in zip(truth,prediction):ax.plot([a[dim],b[dim]],[-a[1],-b[1]],color="#BC7226",alpha=.82,lw=.85,zorder=1);ax.set_axisbelow(True)
        ax.set_title(subject+"  /  "+["frontal","lateral"][view],fontsize=8,loc="left",fontweight="bold")
        if view==0: ax.text(.05,.04,f"MPJPE {error:.0f} mm",transform=ax.transAxes,fontsize=7)
axes[0].plot([],[],color="#BC7226",label="Joint residual")
fig.subplots_adjust(left=.095,right=.995,top=.78,bottom=.19,wspace=.13)
axes[0].legend(loc="lower left",bbox_to_anchor=(0,1.16),ncol=3,frameon=False,fontsize=7)
fig.savefig(root/"paper/figures/metric.pdf",bbox_inches="tight",pad_inches=.035)
