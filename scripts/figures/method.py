from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,sys
O=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(O/"src"))
from motion import PARENT
ink="#203449";c="#007C79";orange="#B76520";grey="#8696A5"
plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":grey,"xtick.labelsize":7,"ytick.labelsize":7})
fig=plt.figure(figsize=(7.05,2.28))
for x,title in [(0,"(a)  Five-frame weights"),(.352,"(b)  Support gate"),(.691,"(c)  Target skeleton")]:
 fig.text(x,.925,title,weight="bold",fontsize=9)
a=fig.add_axes([.061,.25,.243,.55])
v=np.array([.95,.9,.15,.2,.85]);cs=[v[0]]
for z in v[1:]:cs.append((2*cs[-1]+z)/3)
cs=np.array(cs);x=np.arange(-2,3);w=np.exp(-x*x/32)*np.sqrt(cs);w/=w.sum();q=cs.mean();eff=(1-q)/5+q*w
a.bar(x,eff,color=c,width=.56)
a.axhline(.2,color=ink,ls="--",lw=1);a.set(ylim=(0,.285),xticks=x,yticks=[0,.1,.2],xlabel="Frame offset",ylabel="Weight")
a.text(0,.254,"Box (5) = 0.20",ha="center",fontsize=7)
b=fig.add_axes([.385,.25,.25,.55]);x=np.linspace(.15,1,50)
b.plot(x,x,color=c,lw=1.8);b.plot(x,1-x,color=ink,lw=1.5,ls="--");b.axvline(q,color=grey,lw=.7,ls=":");b.scatter(q,q,s=18,color=c);b.set(xlim=(.15,1),ylim=(0,1),xticks=[.15,.5,1],yticks=[0,.5,1],xlabel="Mean confidence  q")
b.text(.18,.52,"Box",color=ink,fontsize=7);b.text(.25,.87,"Weighted",color=c,fontsize=7);b.text(.47,.07,f"q = {q:.2f}",fontsize=7)
fig.text(.33,.004,"Illustrative window    •    CGTR = (1 − q) Box + q Weighted",ha="center",fontsize=7)
ax=fig.add_axes([.672,.04,.345,.81])
pt=np.array([[0,0],[0,.48],[0,.73],[-.2,.48],[-.45,.31],[-.63,.12],[.2,.48],[.45,.31],[.63,.12],[-.13,0],[-.17,-.43],[-.21,-.85],[.13,0],[.17,-.43],[.21,-.85]])
for j in range(1,len(pt)):
 color=c if j in [3,4,5,9,10,11] else orange if j in [6,7,8,12,13,14] else ink
 a,b=pt[PARENT[j]],pt[j];ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.6,color=color,shrinkA=2,shrinkB=2,mutation_scale=8))
ax.scatter(*pt.T,s=11,color=ink)
for j,k,txt in [(2,(.18,.81),'head'),(1,(.26,.63),'chest'),(0,(.40,-.08),'pelvis / root'),(13,(.46,-.46),'knee ≤155°'),(4,(-1.38,.31),'elbow ≤150°'),(11,(-1.18,-.86),'ankle')]:
 ax.annotate(txt,xy=pt[j],xytext=k,fontsize=7,color=ink,va='center',arrowprops=dict(arrowstyle='-',lw=.55,color='#89929F'))
ax.set(xlim=(-1.44,1.42),ylim=(-.98,.93),aspect='equal');ax.axis('off')
fig.savefig(O/"paper/figures/hierarchy.pdf",bbox_inches="tight",pad_inches=.055)
