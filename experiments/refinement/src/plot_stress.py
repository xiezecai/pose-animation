from pathlib import Path
import sys
import pandas as pd
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'experiments/baselines/src'))
from plot_style import setup,plt,grid
setup();d=pd.read_csv(R/'experiments/refinement/results/stress_summary.csv')
fig,axs=plt.subplots(1,3,figsize=(7,2.25))
methods={'box5':('Box (5)','#8794A1'),'frozen_cgtr':('Frozen CGTR','#6F8AA8'),
         'motion_0.05':('Motion prototype','#D99535'),'guard_0.6':('Guard prototype','#137C83')}
for ax,metric,label,factor in zip(axs,['nme','image_angle_variation','recovery_displacement'],
        ['NME (%)','Angular variation (deg/frame²)','Recovery offset (% larger image dimension)'],[100,1,100]):
    for method,(name,color) in methods.items():
        s=d[d.method==method].sort_values('duration')
        ax.plot(s.duration,s[metric]*factor,'o-',markersize=3,color=color,label=name)
    ax.set_xlabel('Corruption duration (frames)');ax.set_ylabel(label);ax.set_xticks([0,1,3,7]);grid(ax)
axs[0].legend(frameon=False,fontsize=6)
fig.tight_layout(w_pad=1.2)
fig.savefig(R/'experiments/refinement/paper/figures/stress_development.pdf')
fig.savefig(R/'experiments/refinement/paper/figures/stress_development.png',dpi=180)
