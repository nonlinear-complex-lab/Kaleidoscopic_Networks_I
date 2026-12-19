"""Plot point-pulse trajectories and the cost formula for the graded star."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

BASE=Path(__file__).resolve().parents[1]
def read(name):
    with (BASE/'data'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def draw():
    runs=read('graded_runs')
    trace=read('graded_trace')
    ink,green,orange,grey,blue='#173449','#007869','#ba4829','#557085','#2c5d9d'
    mpl.rcParams.update({'pdf.fonttype':42,'font.size':9.4,'axes.titlesize':10.3,'text.color':ink,
                        'axes.labelcolor':ink,'axes.edgecolor':grey,'axes.spines.top':False,
                        'axes.spines.right':False,'xtick.labelsize':8.7,'ytick.labelsize':8.7})
    fig,(a,b,c)=plt.subplots(1,3,figsize=(8.9,2.37),gridspec_kw=dict(wspace=.34))
    for ax,title in zip((a,b,c),('a   Center velocity','b   Exchange progress','c   Approach to the bound')):
        ax.set_title(title,loc='left',weight='bold',pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e1e8ec',lw=.55)
    for ax in (a,b):
        ax.set(xlim=(0,3),xticks=[0,1,2,3],xlabel='Time during pulse',ylim=(-.04,1.05),yticks=[0,.25,.5,.75,1])
        ax.set_yticklabels(['0','.25','.50','.75','1'])
    a.set_ylabel(r'$\dot x/p$',labelpad=1)
    b.set_ylabel('Fraction switched',labelpad=1)
    a.axhline(.5,color=ink,ls=(0,(4,3)),lw=.95,zorder=4)
    for n,color in zip([10,20,40],[orange,blue,green]):
        data=[d for d in trace if int(d['n'])==n]
        t,v,f=np.array([(float(d['time']),float(d['velocity_over_p']),int(d['switched'])/(2*n**3)) for d in data]).T
        a.plot(t,v,color=color,lw=1.32)
        b.plot(t,f,color=color,lw=1.5)
        row=next(d for d in runs if int(d['n'])==n)
        b.scatter(float(row['last']),1,c=color,s=16,zorder=3)
        c.scatter(n,float(row['Mh_over_p2']),color=color,s=26,edgecolors='white',lw=.5,zorder=4)
    for k,(n,color) in enumerate(zip([10,20,40],[orange,blue,green])):
        a.text(.24+.93*k,.825,rf'$n={n}$',color=color,ha='left',fontsize=9.2)
    a.text(.29,.64,'Half the drive',color=ink,size=8.4)
    b.text(.08,.84,'Last switch',fontsize=8.5)
    b.annotate('',xy=(1.85,.99),xytext=(1.2,.89),arrowprops=dict(arrowstyle='->',lw=.8,color=grey))
    n=np.geomspace(10.,1.e5,501)
    X=(.75-1./np.sqrt(n))/n**2
    c.plot(n,n**2*X*(1-X+X/n**3),color=ink,lw=1.5)
    c.axhline(.75,ls='--',color=grey,lw=1.1)
    c.set_xscale('log')
    c.set(yticks=[.4,.5,.6,.7,.75],ylim=(.38,.795),ylabel=r'$M h_*/p^2$',xlabel=r'Center stiffness $n$',xlim=(7,1.8e5))
    c.set_xticks([1.e1,1.e2,1.e3,1.e4,1.e5])
    c.xaxis.set_minor_locator(NullLocator())
    c.text(13,.713,r'$T/4$',size=9,color=grey)
    c.text(280,.53,'Exact cost',fontsize=8.6)
    c.annotate('',xy=(1150,.713),xytext=(1150,.57),arrowprops=dict(arrowstyle='->',color=grey,lw=.8))
    fig.savefig(BASE/'figures/graded_flow.pdf',bbox_inches='tight',pad_inches=.045)
if __name__=='__main__':draw()
