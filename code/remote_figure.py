"""A fixed path and a complete binary backbone. Plot the computed tree sweep."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
root=Path(__file__).resolve().parents[1]
with open(root/'data/remote.csv') as f: rows=list(csv.DictReader(f))
ink,grey,green,red,gold='#153447','#90a4b3','#007568','#bc4624','#e9b445'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9.8,'axes.titlesize':10.8,'axes.labelcolor':ink,'axes.edgecolor':grey,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'xtick.color':ink,'ytick.color':ink})
fig,(a,b,c)=plt.subplots(1,3,figsize=(9,2.36),gridspec_kw={'width_ratios':[1,1.1,1.0],'wspace':.42})
for ax,t in zip([a,b,c],['a   Distant hub','b   Degree-three tree','c   Cost on the tree']):
    ax.set_title(t,weight='bold',loc='left',pad=8)
def edge(ax,u,v,col=ink,style='-'):
    ax.plot([u[0],v[0]],[u[1],v[1]],color=col,ls=style,lw=1.65,zorder=0)
def node(ax,u,root=False,color=ink):
    ax.scatter(*u,s=74 if root else 31,fc=gold if root else color,ec=ink if root else 'white',linewidths=.75,zorder=3)
for ax in a,b:ax.set(xlim=(-.4,7.4),ylim=(-.3,3.3));ax.axis('off')
for i in range(4):
    u=(3.5,3.04-.61*i);node(a,u,i==0)
    if i:edge(a,(3.5,u[1]+.61),u)
for i in range(8):
    v=(i,0);col=green if i%2 else red
    edge(a,u,v,col,'-' if i%2 else '--');node(a,v,color=col)
a.text(3.02,3.04,'Force',va='center',ha='right')
a.text(3.93,1.49,'Hub',va='center',ha='left')
for j in range(4):
    for i in range(2**j):
        v=((i+.5)*(8/(2**j))-.5,3-j)
        col=ink if j<3 else green if i%2 else red
        if j:edge(b,((i//2+.5)*(8/(2**(j-1)))-.5,4-j),v,col,'--' if col==red else '-')
        node(b,v,j==0,col)
b.text(3,3,'Force',va='center',ha='right')
M=np.array([int(q['switches_per_reversal']) for q in rows])
z=np.array([float(q['h_min'])/float(q['p'])**2 for q in rows])
x=np.geomspace(8,64,160)
c.loglog(x,(1-np.exp(-3))**2/(128*(x-1)**2),ls='--',color=ink,lw=1.4,label='Lower bound')
c.loglog(M,z,'o-',color=green,ms=4.2,lw=1.5,label='Computed')
c.set_xticks(M,labels=M);c.set_xlabel('Spokes exchanged  $M$');c.set_ylabel('$h_*/p^2$',labelpad=1)
c.xaxis.set_minor_locator(mpl.ticker.NullLocator())
c.grid(axis='y',alpha=.35)
c.text(26,.000049,'Computed',color=green,size=8.5)
c.text(7.9,.000006,'Lower bound',size=8.2)
c.loglog(x,.007/x,ls=':',color='#785392',lw=1.5)
c.text(28,.00043,'$1/M$ slope',color='#66407b',size=8.5)
c.set_xlim(7.1,71);c.set_ylim(1.35e-6,.0011)
c.set_xticks(M,labels=[str(v) for v in M]);c.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
fig.savefig(root/'figures/remote.pdf',bbox_inches='tight',pad_inches=.035)

