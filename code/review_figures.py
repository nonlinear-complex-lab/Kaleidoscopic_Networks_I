"""Vector illustrations of the models and direct plots of repeated-pulse data."""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from pathlib import Path
import csv
base=Path(__file__).resolve().parents[1]
ink,grey,light,green,fire,blue='#173449','#536d80','#dfebee','#008675','#ca542c','#3763a2'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9.2,'axes.titlesize':10,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':grey,'axes.spines.top':False,'axes.spines.right':False,'xtick.color':grey,'ytick.color':grey,'xtick.labelsize':8.6,'ytick.labelsize':8.6})
def finish(f,s):
    f.savefig(base/'figures'/(s+'.pdf'),bbox_inches='tight',pad_inches=.035)
    plt.close(f)
def dot(a,x,y,c=ink,sz=55):
    a.scatter([x],[y],s=sz,facecolors=c,edgecolors='white',lw=1,zorder=10)
def line(a,x,y,z,w,c=grey,lw=1.8,ls='-'):
    a.plot([x,z],[y,w],color=c,ls=ls,lw=lw,zorder=1)
def arr(a,x,y,z,w,c=ink):
    a.annotate('',(z,w),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.4,color=c,shrinkA=0,shrinkB=0))
def title(a,label):
    a.set_title(label,fontweight='bold',color=ink,loc='left',pad=8)
f,axes=plt.subplots(1,3,figsize=(8.35,1.53),gridspec_kw={'wspace':.18})
for a,t in zip(axes,['a   One candidate bond','b   Two private partners','c   A shared partner']):
    title(a,t);a.axis('off');a.set_xlim(0,10);a.set_ylim(0,6)
a,b,c=axes
a.axvspan(3.05,6.95,.29,.83,color=light)
for r,l in [(3.05,r'$r^{\rm on}$'),(6.95,r'$r^{\rm off}$')]:
    line(a,r,1.5,r,5.3,grey,.9,':');a.text(r,.69,l,ha='center')
arr(a,.28,1.7,9.7,1.7)
a.text(9.9,.8,r'$d$',ha='right')
for xx,s,z in [(1.34,'form',green),(5,'retain',grey),(8.55,'break',fire)]:a.text(xx,3.3,s,ha='center',color=z,weight='bold')
line(b,.35,1.25,9.65,1.25);dot(b,.8,1.25);dot(b,5,1.25,ink,105);dot(b,9.2,1.25)
line(b,2.15,4.15,7.85,4.15,grey)
for x,s,v in [(2.15,r'$z_i^+$',fire),(7.85,r'$z_i^-$',green)]:
    dot(b,x,4.15,v,86);line(b,x,4.15,5,1.25,v,2.4,'-' if x<5 else '--');b.text(x,5.05,s,ha='center')
b.text(5,.06,r'$x_i$',ha='center')
for j,y in enumerate([4.6,2.9,1.2]):
    for k,x in enumerate([1.3,5,8.7]):dot(c,x,y)
    if j<2:line(c,5,y,8.7,y,fire,2.6)
    if j>0:line(c,1.3,y,5,y,green,2.6)
    if j<2:arr(c,5,y-.47,5,y-1.22,grey)
for x,s in zip([1.3,5,8.7],['0','1','2']):c.text(x,5.27,s,ha='center')
finish(f,'unit')
f,axes=plt.subplots(1,3,figsize=(8.35,2.56),gridspec_kw={'wspace':.18})
colors=[green,blue,fire,'#826196']
for a,t in zip(axes,['a   Four competing arms','b   Trigger directions','c   Resting graphs']):
    title(a,t);a.axis('off');a.set_xlim(-1.39,1.39);a.set_ylim(-1.39,1.39);a.set_aspect('equal')
a,b,c=axes
eps=.01/16;L=1.4+eps;p=1.2*eps
angles=[np.rad2deg(np.arccos((L**2+q**2-1.4**2)/(2*L*q))) for q in [p,p*(1-np.exp(-3))]]
for j,(u,col) in enumerate(zip(np.array([[1,0],[0,1],[-1,0],[0,-1]]),colors)):
    for i in range(4):
        line(a,*(u*.271*i),*(u*.271*(i+1)),col if i%2 else grey,3.1 if i%2 else 1.3,'-' if i%2 else ':')
        dot(a,*(u*.271*(i+1)),col,26)
    a.text(*(u*1.29),'ENWS'[j],ha='center',va='center',color=col,weight='bold')
    for rad,ang,wd in [(1.03,angles[0],.18),(.795,angles[1],.47)]:
        b.add_patch(Wedge((0,0),rad,j*90-ang,j*90+ang,width=wd,facecolor=col))
    b.text(*(u*1.23),'ENWS'[j],ha='center',va='center',weight='bold',color=col)
    arr(c,*(u*.23),*(u*.78),col)
    c.add_patch(plt.Circle(u*1.025,.204,color=col));c.text(*(u*1.025),'ENWS'[j],ha='center',va='center',color='white',weight='bold')
dot(a,0,0,ink,70)
b.text(0,0,'pulse',ha='center',va='center',fontsize=8)
c.add_patch(plt.Circle((0,0),.2,color=ink));c.text(0,0,'0',ha='center',va='center',color='white',weight='bold')
c.text(.36,.46,'hold',color=grey,rotation=35,fontsize=8)
c.annotate('',(.17,.135),(.125,.18),arrowprops=dict(arrowstyle='->',color=grey,connectionstyle='arc3,rad=-5',lw=1.1))
finish(f,'arms')
def read(fname):
    return list(csv.DictReader(open(base/'data'/('repeat_'+fname+'.csv'))))
blocks=read('blocks');states=read('states')
f,(a,b,c)=plt.subplots(1,3,figsize=(8.95,2.65),gridspec_kw={'wspace':.37})
for g,t in zip([a,b,c],['a   Switches per pulse','b   Distinct graphs visited','c   Long-run radius CDF']):
    title(g,t);g.grid(axis='y',color=light,lw=.8);g.set_axisbelow(True)
for amp,color,mark in [(.6,blue,'s'),(.9,fire,'o'),(1.2,green,'^')]:
    rows=[r for r in blocks if float(r['amp'])==amp and int(r['menu'])==24]
    def val(key):return np.array([float(r[key]) for r in rows])
    a.plot(val('hi'),val('expected_S'),c=color,lw=1.6)
    a.scatter(val('hi'),val('mean_S'),s=19,marker=mark,color=color,ec='white',lw=.42,zorder=4)
    b.plot(val('hi'),val('distinct'),marker=mark,lw=1.5,c=color,ms=4,label=f'{amp:.2f}')
    law=sorted((float(r['rho']),float(r['limit_prob'])) for r in states if float(r['amp'])==amp and int(r['menu'])==24 and float(r['limit_prob'])>0)
    x,y=np.array(law).T
    c.step(np.r_[.03,x,1.25],np.r_[0,np.cumsum(y),1],where='post',lw=1.65,c=color)
for g in [a,b]:
    g.set_xscale('log',base=2);g.set_xticks([1,8,64,512,4096],['1','8','64','512','4096']);g.set_xlabel('Pulse number')
a.set_yscale('symlog',linthresh=.12,linscale=.47)
a.set_yticks([0,.1,.3,1,3,6],['0','0.1','0.3','1','3','6']);a.set_ylim(-.014,7.5)
b.legend(frameon=False,fontsize=8.5,loc='upper left',labelspacing=.26,handlelength=1.3)
b.set_ylim(.7,16)
c.set_xscale('log');c.set_xticks([.05,.1,.25,.5,1],['.05','.1','.25','.5','1']);c.set_xlim(.03,1.25)
c.axvline(.4208239312,ls=':',lw=1.1,color=grey);c.text(.378,.97,'start',ha='right',va='top',fontsize=8,color=grey)
c.set_xlabel(r'Equilibrium radius $\rho_B$');c.set_ylim(-.04,1.07)
finish(f,'history')
