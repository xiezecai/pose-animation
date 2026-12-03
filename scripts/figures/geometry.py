from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
R=Path(__file__).resolve().parents[2]; V=R/'experiments/refinement'; P=R/'paper'
sys.path.insert(0,str(R/'src'));from motion import PARENT,LENGTH
mpl.rcParams.update({'font.size':8,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#89929F','axes.linewidth':.6})
c='#087E80';orange='#B46A28';ink='#253648'
fig,ax=plt.subplots(1,5,figsize=(7.05,1.55),layout='constrained')
for a,t in zip(ax[:4],[1,40,80,120]):
 im=Image.open(P/'figures'/f'walk{t}.png');a.imshow(im);a.axis('off');a.set_title(f'Frame {t}',loc='left',fontsize=8)
root=np.load(V/'output/locomotion.npz')['root'];a=ax[-1];a.plot(root[:,0],root[:,1],color=c,lw=1.8);a.scatter(root[[0,-1],0],root[[0,-1],1],color=[ink,orange],s=17);a.set_title('Root path',fontsize=8,loc='left');a.set_xlabel('x (units)');a.set_ylabel('y');a.tick_params(labelsize=6)
fig.savefig(P/'figures/walking.pdf',bbox_inches='tight',pad_inches=.025)
fig,ax=plt.subplots(figsize=(3.28,2.05));pt=np.array([[0,0],[0,.48],[0,.73],[-.2,.48],[-.45,.31],[-.63,.12],[.2,.48],[.45,.31],[.63,.12],[-.13,0],[-.17,-.43],[-.21,-.85],[.13,0],[.17,-.43],[.21,-.85]])
for j in range(1,len(pt)):
 color=c if j in [3,4,5,9,10,11] else orange if j in [6,7,8,12,13,14] else ink
 a,b=pt[PARENT[j]],pt[j];ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.6,color=color,shrinkA=2,shrinkB=2,mutation_scale=8))
ax.scatter(*pt.T,s=11,color=ink)
for j,k,txt in [(2,(.18,.81),'head'),(1,(.26,.63),'chest'),(0,(.40,-.08),'pelvis / root'),(13,(.46,-.46),'knee ≤155°'),(4,(-1.38,.31),'elbow ≤150°'),(11,(-1.18,-.86),'ankle')]:
 ax.annotate(txt,xy=pt[j],xytext=k,fontsize=7,color=ink,va='center',arrowprops=dict(arrowstyle='-',lw=.55,color='#89929F'))
ax.set(xlim=(-1.44,1.42),ylim=(-.98,.93),aspect='equal');ax.axis('off');fig.savefig(P/'figures/hierarchy.pdf',bbox_inches='tight',pad_inches=.04)
def table(file,key,caption,label,data,methods,cols,headers):
 rows=[]
 for m,name in methods:
  d=data.loc[m];values=[name]+[fmt.format(d[col]*scale) for col,fmt,scale in cols]
  rows.append(' & '.join(values)+r' \\')
 (P/file).write_text(r'\begin{table}[t]\centering\small'+'\n'+r'\caption{\textbf{'+key+r'.} '+caption+r'}\label{'+label+'}\n'+r'\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}l'+'r'*len(cols)+r'@{}}\toprule'+'\n'+headers+r' \\\midrule'+'\n'+'\n'.join(rows)+r' \bottomrule\end{tabular}\end{table}')
d=pd.read_csv(R/'experiments/baselines/results/final_test/summary.csv').set_index('method')
table('legacytable.tex','Choosing the temporal baseline','Earlier frozen test, 96 clips. The buffer counts future frames. Variation is in degrees/frame$^2$.','tab:legacy',d,list(zip(['raw','ema','one_euro','predictive','gaussian3','gaussian5','median5','quadratic5','mean5','complete'],['Raw','EMA','One Euro','Predictive','Gaussian (3)','Gaussian (5)','Median (5)','Quadratic (5)','Box (5)','Box + limits'])),[('buffering_frames','{:.0f}',1),('nme','{:.3f}',100),('pck05','{:.2f}',100),('rig_accel','{:.3f}',1)],r'Method & Buffer & NME (\%) & PCK (\%) & Var.')
d=pd.read_csv(V/'results/final/summary.csv').set_index('method')
table('primarytable.tex','Testing confidence refinement','Frozen 64-clip test. All methods use the same detector outputs and joint limits. The final two rows ablate individual CGTR terms.','tab:primary',d,list(zip(['raw','one_euro','gaussian5','mean5','cgtr','no_confidence','no_protection'],['Raw','One Euro','Gaussian (5)','Box (5)',r'\textbf{CGTR}','No conf. weight','No support gate'])),[('nme','{:.4f}',100),('pck05','{:.2f}',100),('rig_variation','{:.3f}',1)],r'Method & NME (\%) & PCK (\%) & Var.')


import json
fig,ax=plt.subplots(figsize=(3.25,1.65),layout="constrained")
samples=json.loads((V/"results/display_latency_streaming.json").read_text())["samples"]
elapsed=np.array([row["latency_ms"] for row in samples]);frame=[row["frame"] for row in samples]
ax.plot(frame,elapsed,color=c,lw=.9)
ax.axhline(np.percentile(elapsed,95),ls="--",color=orange,lw=1,label="95th percentile")
ax.axhline(np.median(elapsed),ls=":",color=ink,lw=1,label="Median")
ax.legend(frameon=False,ncol=2,fontsize=6,loc="upper center",bbox_to_anchor=(.5,1.24))
ax.set(xlabel="Source frame",ylabel="Latency (ms)")
ax.grid(axis="y",color="#E1E6E9",lw=.5)
fig.savefig(P/"figures/latency.pdf",bbox_inches="tight",pad_inches=.035)
