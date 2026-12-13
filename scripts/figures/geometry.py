from pathlib import Path
import json
import numpy as np,matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
R=Path(__file__).resolve().parents[2]
O=R/"paper/figures"
V=R/"experiments/refinement"
ink="#203449";teal="#007C79";amber="#B76520";grey="#798A9D"
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"axes.edgecolor":"#ADBAC6","text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"xtick.labelsize":7,"ytick.labelsize":7,"axes.titleweight":"bold","axes.titlesize":9,"legend.fontsize":7,"legend.frameon":False,"axes.axisbelow":True})
def save(fig,n):
 fig.savefig(O/(n+".pdf"),bbox_inches="tight",pad_inches=.045,dpi=300)
 plt.close(fig)
fig,axs=plt.subplots(1,5,figsize=(7.05,1.95),gridspec_kw={"width_ratios":[1,1,1,1,1.8]})
fig.subplots_adjust(left=.005,right=.99,top=.86,bottom=.1,wspace=.075)
root=np.load(V/"output/locomotion.npz")["root"]
for a,t in zip(axs[:4],[1,40,80,120]):
 im=np.array(Image.open(R/f"paper/figures/walk{t}.png"));a.imshow(im);a.set_xlim(0.18*im.shape[1],.82*im.shape[1]);a.set_ylim(.945*im.shape[0],.025*im.shape[0]);a.axis("off");a.set_title(f"Frame {t}",fontsize=8,pad=4)
a=axs[-1];a.plot(root[:,0],root[:,1],lw=1.6,color=teal)
for i,t in enumerate([1,40,80,120]):
 x,y=root[t-1,:2];print(t,x,y);a.scatter(x,y,s=20,color=ink if i<3 else amber,zorder=4)
 a.annotate(str(t),(x,y),xytext=[(0,-11),(-6,5),(4,5),(0,-11)][i],textcoords="offset points",ha="center",fontsize=7)
a.axis("equal");a.set_aspect("equal",adjustable="box");a.set(xlim=(-.31,.65),ylim=(-.16,.22),xticks=[0,.25,.5],yticks=[0,.1],xlabel="x (model units)")
a.tick_params(labelsize=6,pad=1);a.set_title("Root path (x, y)",fontsize=8,pad=4)
a.set_position([.735,.18,.25,.57])
save(fig,"walking")
fig,a=plt.subplots(figsize=(3.35,1.72),layout="constrained")
samples=json.loads((V/"results/display_latency_streaming.json").read_text())["samples"]
elapsed=[v["latency_ms"] for v in samples];frame=[v["frame"] for v in samples]
a.plot(frame,elapsed,color=teal,lw=.85);a.set(xlabel="Source frame",ylabel="Latency (ms)",yticks=[87,88,89,90,91],ylim=(86.5,91.8))
for q,c,t in [(95,amber,"P95"),(50,ink,"Median")]:
 y=np.percentile(elapsed,q);a.axhline(y,ls="--" if q==95 else ":",lw=1,color=c,label=f"{t}  {y:.1f} ms")
a.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1),columnspacing=1.1);a.grid(axis="y",lw=.45,color="#E1E6E9")
save(fig,"latency")
