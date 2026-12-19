"""All displays in the phenomenology section use the time-resolved simulations."""
from pathlib import Path
import numpy as np
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from flow import start,Pulse,U
import paired_front as fr

navy='#15324a';teal='#008278';rust='#cc4b29';gold='#e39a21';grey='#8296a6';pale='#e3eaee';blue='#395991'
root=Path(__file__).resolve().parents[1]
out=root/'figures';out.mkdir(exist_ok=True)
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9.25,'axes.titlesize':10,'axes.titleweight':600,
    'text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':grey,'axes.spines.top':False,'axes.spines.right':False,
    'xtick.color':'#41596A','ytick.color':'#41596A','xtick.labelsize':8.5,'ytick.labelsize':8.5,
    'xtick.major.size':2.8,'ytick.major.size':2.8,'legend.fontsize':8.5,'legend.frameon':False,
    'axes.axisbelow':True,'mathtext.fontset':'dejavusans','savefig.pad_inches':.035})
p,r=start()
a,b=[Pulse(p,r,x,T=4,h=.0125) for x in [345,346]]
def end(f,name):
    f.savefig(out/(name+'.pdf'),bbox_inches='tight')
    plt.close(f)
def line(ax,t):
    ax.set_title(t,loc='left',pad=6)
    ax.grid(axis='y',color=pale,lw=.6)
def draw(ax,X,g,chg=True,S=None,t=0,ghost=False):
    ax.set_xlim(-2.92,3.04);ax.set_ylim(-1.91,2.14);ax.set_aspect('equal')
    ax.axis('off')
    if ghost:
        ax.scatter(*r.X.T,s=12,fc='white',ec=grey,lw=.55,zorder=1)
        ax.add_collection(LineCollection(np.stack((r.X,X),axis=1),color='#afc0c8',lw=.65))
    if chg:
        rm=r.g&~g
        ax.add_collection(LineCollection(np.stack((X[p.i[rm]],X[p.j[rm]]),axis=1),color=rust,lw=1,ls=(0,(2.5,2)),zorder=2))
    for m,col,lw in [(r.g&g,'#49657a',1.35),(g&~r.g,teal,2.65)]:
        ax.add_collection(LineCollection(np.stack((X[p.i[m]],X[p.j[m]]),axis=1),color=col,lw=lw,zorder=3))
    ax.scatter(*X.T,s=17,c=navy,ec='white',lw=.38,zorder=4)
    ax.scatter(*X[p.ind],s=48,c=gold,ec=navy,lw=.8,zorder=6)
    if S and t<S.T:
        ax.annotate('',X[p.ind]+S.f*.96,X[p.ind],arrowprops=dict(arrowstyle='-|>',color='#c07b00',lw=1.6,shrinkA=3,shrinkB=0,mutation_scale=9),zorder=5)
def opening():
    f,axes=plt.subplots(2,3,figsize=(7.32,3.97))
    f.subplots_adjust(wspace=.04,hspace=.26,top=.89,bottom=.175)
    for j,title in enumerate(['Under load   ·   t = 2.2','At release   ·   t = 4','Relaxed   ·   t = 32']):
        axes[0,j].set_title(title,pad=7,fontsize=9.35)
    for i,s in enumerate([a,b]):
        for j,t in enumerate([2.2,4.,32.]):
            ax=axes[i,j]
            x,g,_=s.at(t);draw(ax,x,g,True,s,t)
            if not j:ax.text(-.04,.53,str(s.angle)+'°',transform=ax.transAxes,ha='right',va='center',fontsize=12,weight='bold',color=blue if i==0 else teal)
            ax.text(.01,-.085,'{} changed'.format((r.g^g).sum()),transform=ax.transAxes,ha='left',fontsize=8.6,weight=600,color=navy)
    h=[Line2D([0],[0],color=c,lw=w,ls=st,label=lab) for lab,c,w,st in [('Retained',navy,1.5,'-'),('Formed',teal,2.5,'-'),('Lost',rust,1.2,'--')]]
    h+=[Line2D([0],[0],marker='o',ls='',mfc=gold,mec=navy,ms=6.5,label='Driven site')]
    f.legend(handles=h,ncol=4,loc='lower center',bbox_to_anchor=(.505,-.008))
    end(f,'turn')
def mechanism():
    f,ax=plt.subplots(3,1,figsize=(7.15,4.72),sharex=True,gridspec_kw={'height_ratios':[1.1,1.,1.]})
    f.subplots_adjust(hspace=.39,top=.96,bottom=.11,left=.12,right=.965)
    frz=Pulse(p,r,346,T=4,frozen=True)
    for z,t in zip(ax,['(a)  Distance between sites 13 and 18','(b)  Speed of the full network','(c)  Change in internal energy']):
        line(z,t)
        z.axvspan(0,4,facecolor='#fff5dc',zorder=-2)
        z.axvline(4,color='#a1751b',lw=.85,ls=(0,(3,2)))
        z.set_xlim(0,7);z.set_xticks(np.arange(8))
    for s,col,style in [(frz,blue,'--'),(b,teal,'-')]:
        tt=[];x=[];v=[];en=[]
        for q in s.parts:
            if q.t>=7:break
            t=np.linspace(q.t,min(7,q.end),int((min(7,q.end)-q.t)/.007)+3)
            X=q.at(t)
            tt.extend(t);x.extend(np.linalg.norm(X[:,12]-X[:,17],axis=1))
            v.extend(np.linalg.norm(q.v(t),axis=(1,2)))
            en.extend([U(p,q.g,z)-r.energy for z in X])
        for z,val in zip(ax,[x,v,en]):z.plot(tt,val,color=col,lw=1.65,ls=style)
    for q in b.events:
        color=rust if q.g[q.edge] else teal
        ax[1].plot(q.end,np.linalg.norm(b.at(q.end)[2]),'o',color=color,ms=4,mec='white',mew=.4)
    ax[0].axhline(p.off[33],color=rust,lw=.95,ls=':')
    ax[0].set(ylim=(.4,2.16),yticks=[.5,1.2,1.9])
    ax[0].text(6.96,.95,'Rupture threshold',c=rust,ha='right',fontsize=8.7)
    ax[0].annotate('First loss',xy=(1.771,.785),xytext=(.3,1.54),arrowprops=dict(arrowstyle='->',lw=.85,color=navy),fontsize=8.5)
    ax[0].text(4.08,1.49,'Release',color='#8b6411',fontsize=8.4)
    ax[1].set(ylim=(-.05,1.72),yticks=[0,.75,1.5])
    ax[2].set(ylim=(-1.61,.32),yticks=[-1.5,-.75,0],xlabel='Time')
    ax[2].text(5.28,-.38,'Bonds fixed',color=blue,fontsize=8.6)
    ax[2].text(5.28,-1.23,'Bonds switch',color=teal,fontsize=8.6)
    end(f,'mechanism')
def sectors():
    rows=list(csv.DictReader(open(root/'data'/'flow_angular.csv')))
    f,aa=plt.subplots(2,1,figsize=(7.12,3.50),sharex=True)
    f.subplots_adjust(hspace=.50)
    marks={};colors=[teal,'#dd9b26',blue,'#9979ae','#cd5527','#60a5c2','#176042','#c17595','#47546d','#aaa03e','#468fa4','#75322d','#398c5c','#7b558f','#333e51','#cf8153']
    for ax,q in zip(aa,[4.,1.65]):
        g=[r for r in rows if float(r['T'])==q]
        line(ax,(' (a)  Long hold' if q==4 else ' (b)  Short hold')+'   ·   T = %g'%q)
        xx=np.arange(361)-.5;dist=np.array([int(r['D']) for r in g])
        ax.stairs(dist,xx,baseline=None,color=navy,lw=1.45,zorder=4)
        ax.fill_between(range(360),0,dist,step='mid',color='#deebee',alpha=.8)
        for k,rr in enumerate(g):
            if rr['end_mask'] not in marks: marks[rr['end_mask']]=len(marks)
        ix=np.array([marks[r['end_mask']] for r in g])
        ax.imshow(ix[None,:],origin='lower',extent=[-.5,359.5,-3.3,-1.25],interpolation='nearest',aspect='auto',cmap=ListedColormap(colors),vmin=0,vmax=len(colors)-1)
        ax.set(xlim=(-.5,359.5),ylim=(-3.5,12.9),yticks=[0,4,8,12],xticks=np.arange(0,360,30),ylabel='Changed')
        ax.spines.left.set_bounds(0,12)
        ax.text(340,9.6,'%d resting graphs'%len(set(ix)),ha='right',fontsize=8.7)
    aa[-1].set_xlabel('Direction of the pulse (degrees)')
    end(f,'sectors')
def fronts():
    ev,bx=fr.run()
    f=plt.figure(figsize=(7.14,4.45))
    gs=f.add_gridspec(2,2,height_ratios=[1.1,1],width_ratios=[1,1.1],hspace=.64,wspace=.36)
    z=f.add_subplot(gs[0,0]);y=f.add_subplot(gs[0,1]);w=f.add_subplot(gs[1,:])
    line(z,'(a)  First rupture at site 30');line(y,'(b)  Two moving boundaries');line(w,'(c)  Shapes of the mobile chain')
    q=bx[0];T=np.linspace(.74,2.4,350)
    h=np.array([1e6*(fr.B[fr.SITE]@q.eval(t)-fr.a) for t in T])
    z.axhline(730,color=rust,ls=':',lw=1.3)
    z.axhline(1e6*fr.AMP*fr.static_check()['static_gain'],color=blue,ls='--',lw=1.1)
    z.plot(T,h,color=navy,lw=1.65)
    z.scatter([ev[0]['time']],[730],s=29,ec='white',lw=.5,c=rust,zorder=4)
    z.text(2.35,734.8,'Break',ha='right',color=rust,fontsize=8.4)
    z.text(2.35,719.95,'Static',ha='right',color=blue,fontsize=8.4)
    z.set(xlim=(.74,2.4),xticks=[.8,1.2,1.6,2.,2.4],ylim=(716,738),yticks=[720,725,730,735],xlabel='Time',ylabel=r'Gap increase  ($10^{-6}$)')
    e0=np.array([next(e['time'] for e in ev if e['site0']==i and e['event']=='break') for i in range(fr.N)])
    e1=np.array([next(e['time'] for e in ev if e['site0']==i and e['event']=='form') for i in range(fr.N)])
    loc=np.arange(fr.N)+1
    y.fill_between(loc,0,e0,color='#f5e2d9')
    y.fill_between(loc,e1,6,color='#ccebe4')
    y.plot(loc,e0,c=rust,lw=1.5);y.plot(loc,e1,c=teal,lw=1.5)
    y.axhline(fr.HOLD,color=navy,lw=1.,ls='--')
    y.text(5,1.53,'Old',color=rust,fontsize=8.25)
    y.text(30,4.47,'New',color=teal,ha='center',weight='bold')
    y.text(45,3.26,'Free',ha='center',fontsize=8.4,color=navy)
    y.set(xticks=[1,15,30,45,59],xlabel='Site',ylabel='Time',yticks=[0,2,4,6],xlim=(1,59),ylim=(0,6))
    for t,col,sty in [(0,grey,'--'),(2.5,rust,'-'),(4.1,blue,'-'),(6.,teal,'-'),(18.,navy,'--')]:
        v=fr.sample(bx,t)[0][:fr.N]
        w.plot(loc,v,color=col,ls=sty,lw=1.65,label='t = %g'%t)
    w.set(xlim=(1,59),ylim=(-.42,.42),xticks=[1,10,20,30,40,50,59],yticks=[-.36,0,.36],ylabel=r'State $x_i$',xlabel='Site')
    w.legend(loc='upper center',bbox_to_anchor=(.5,-.37),ncol=5,columnspacing=1.25)
    end(f,'front')
if __name__=='__main__':
    opening();mechanism();sectors();fronts()
