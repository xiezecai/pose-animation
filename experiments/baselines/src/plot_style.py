"""Shared publication styling: consistent method colors and physical figure sizes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS={'raw':'#8794A1','ema':'#B6A5CB','one_euro':'#D99535','predictive':'#9471B0','mean5':'#6F8AA8','median5':'#B87965','quadratic5':'#8E9C64','gaussian3':'#56A5AC','gaussian5':'#137C83','complete':'#137C83'}
LABELS={'raw':'Raw','ema':'EMA','one_euro':'One Euro','predictive':'Predictive','mean5':'Box (5)','median5':'Median (5)','quadratic5':'Quadratic (5)','gaussian3':'Gaussian (3)','gaussian5':'Gaussian (5)','complete':'Buffered + constrained'}
def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#81909A','axes.labelcolor':'#172B3A','text.color':'#172B3A','xtick.color':'#435565','ytick.color':'#435565',
        'axes.linewidth':.65,'lines.linewidth':1.5,'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':.025})
def panel(ax,label,title):
    ax.set_title(f'({label}) {title}',loc='left',fontweight='bold',pad=9)
def grid(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color='#DCE3E8',linewidth=.5)
