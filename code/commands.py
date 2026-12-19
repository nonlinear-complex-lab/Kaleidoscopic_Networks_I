"""Reachable masks for k=3 and normalized budgets in two-node trials."""
import numpy as np
import csv,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
colors=['#14786e','#354d9c','#bd4b23'];ink='#143047'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9.2,'axes.titlesize':10.6,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#61758a','axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':8.5,'ytick.labelsize':8.5})
fig,axes=plt.subplots(1,3,figsize=(8.9,2.40),gridspec_kw=dict(width_ratios=[.97,.97,1.16],wspace=.3))
for k,ax in enumerate(axes[:2]):
    ax.set_title(['a   Write once','b   Write and erase'][k],loc='left',weight='bold')
    P=[(-1.13,0),(1.13,0),(-1.13,3),(1.13,3),(-.41,1),(.41,1),(-.41,2),(.41,2)]
    for v in range(8):
        for j in range(3):
            if v&(1<<j):continue
            w=v+(1<<j)
            a=np.array(P[v]);b=np.array(P[w])
            A=FancyArrowPatch(a,b,arrowstyle='<|-|>' if k else '-|>',color=colors[j],lw=1.35,mutation_scale=8.3,shrinkA=10,shrinkB=10)
            ax.add_patch(A)
        ax.text(*P[v],format(v,'03b'),ha='center',va='center',weight='bold',family='monospace',fontsize=8.2,bbox=dict(boxstyle='round,pad=.19',fc='#e1ecf0',ec='none'))
    ax.set_xlim(-1.38,1.38);ax.set_ylim(-.38,3.37);ax.axis('off')
c=axes[-1]
c.set_title('c   A sharp energy bound',loc='left',weight='bold')
t=np.geomspace(1e-4,.101,151)
c.axhline(.5,ls='--',color=ink,lw=1.2)
c.plot(t,(2-5*t+2*t*t)/(4*(1+t)),color=colors[0],lw=2)
for row in csv.DictReader(open(ROOT/'data/sharp.csv')):
    if int(row['initial'])==0 and int(row['target'])==1:
        c.scatter(float(row['p']),float(row['h_over_p2']),s=24,facecolor='white',edgecolor=colors[0],lw=1.3,zorder=4)
c.set_xscale('log');c.set_xlim(7e-5,.14);c.set_ylim(.32,.522);c.set_yticks([.35,.4,.45,.5])
c.set_xlabel('Pulse amplitude  $p$');c.text(.00011,.414,r'$h/p^2$',color=colors[0],size=12)
c.grid(axis='y',lw=.65,alpha=.3)
fig.savefig(ROOT/'figures/commands.pdf',bbox_inches='tight',pad_inches=.04)

