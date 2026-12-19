"""Figure 4. Analytic bound and directly integrated alternating-sign stars."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def read(n):
    with (root/'data'/f'{n}.csv').open() as f:
        return list(csv.DictReader(f))
rows=read('one_sided')
traj=read('one_sided_trace')
ink,green,orange,light='#142F43','#007168','#b64922','#a4b3b9'
plt.rcParams.update({'pdf.fonttype':42,'font.size':9.2,'axes.labelcolor':ink,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':light,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titlesize':10.3})
fig,axes=plt.subplots(1,3,figsize=(9,2.35),gridspec_kw=dict(wspace=.34,width_ratios=[1.12,1,1]))
for ax,title in zip(axes,['a   Cost per switch','b   Short hold,  T = 3','c   Longer hold,  T = 24']):
    ax.set_title(title,weight='bold',loc='left',pad=8)
    ax.grid(axis='y',lw=.55,color='#dbe4e5')
    ax.set_axisbelow(True)
a=axes[0]
x=np.linspace(0,5.3,500)
a.plot(x,np.minimum(x/4,.5),dashes=[3,2],color='#8297a7',lw=1.3)
a.plot(x,.5*np.tanh(.5*x),color=ink,lw=1.65)
for count,color,marker in [(5,orange,'s'),(25,green,'o')]:
    m=[z for z in rows if z['design']=='alternating' and int(z['N'])==count]
    a.scatter([float(z['T'])/count for z in m],[float(z['h_min_over_p2']) for z in m],color=color,edgecolor='white',s=30 if count==5 else 22,linewidth=.55,marker=marker,zorder=4)
a.text(2.28,.53,'Separate bounds',size=8.3,color='#516577')
a.text(2.7,.282,'$m=25$',size=8.5,color=green)
a.text(2.7,.188,'$m=5$',size=8.5,color=orange)
a.scatter([2.46,2.46],[.30,.21],marker='o',s=0)
for y,mk,col in [(.302,'o',green),(.209,'s',orange)]:a.scatter(2.44,y,marker=mk,color=col,s=19)
a.set(xlim=(0,5.35),ylim=(0,.605),yticks=[0,.25,.50],xticks=[0,1,2,3,4,5],xlabel='Duration per switch  $T/m$',ylabel='$h_*/p^2$')
for ax,T in zip(axes[1:],[3,24]):
    vs=[z for z in traj if float(z['T'])==T and int(z['command'])==1]
    t,v,s=(np.array([float(z[k]) for z in vs]) for k in ['t','velocity_over_p','switches'])
    ax.axhline(.5,color='#526f82',lw=1,ls='--')
    ax.plot(t,v,color=green,lw=1.28)
    ii=np.flatnonzero(np.diff(s)>0)+1
    assert len(ii)==12
    ax.scatter(t[ii],v[ii],color=orange,s=9,zorder=3,linewidths=.3,edgecolor='white')
    ax.set(xlim=(-.03*T,T*1.02),ylim=(-.04,1.08),yticks=[0,.5,1],xticks=np.linspace(0,T,4),xlabel='Time',ylabel=r'$\dot x/p$',yticklabels=['0','0.5','1'])
fig.savefig(root/'figures'/'crossover.pdf',bbox_inches='tight',pad_inches=.045)

