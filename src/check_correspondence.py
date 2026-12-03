"""Save anatomical correspondence overlays for deterministic sample frames."""
from pathlib import Path
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from motion import MP,GT
ROOT=Path(__file__).resolve().parents[1]
ids=['1062','1754','2141','0005'];fig,axs=plt.subplots(2,2,figsize=(10,8))
for ax,sid in zip(axs.flat,ids):
    d=np.load(ROOT/'experiments/pilot/results/cache'/f'{sid}.npz');t=len(d['xy'])//2
    file=sorted((ROOT/'data/Penn_Action/frames'/sid).glob('*.jpg'))[t]
    ax.imshow(cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB))
    truth=d['gt'][t,GT];pred=d['xy'][t,MP];visible=d['visible'][t,GT].astype(bool)
    ax.scatter(truth[visible,0],truth[visible,1],s=24,facecolors='none',edgecolors='lime',label='Annotation')
    ax.scatter(pred[:,0],pred[:,1],s=14,c='red',marker='+',label='Prediction')
    for i in range(12):
        if visible[i]:ax.plot([truth[i,0],pred[i,0]],[truth[i,1],pred[i,1]],color='yellow',lw=.6)
    ax.set_title(f'{sid} frame {t+1}');ax.axis('off')
axs[0,0].legend(loc='lower left',fontsize=8)
fig.tight_layout();fig.savefig(ROOT/'experiments/pilot/results/correspondence.png',dpi=120)
