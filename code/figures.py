"""Vector artwork for the paper, generated from the archived experiment tables."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np,csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter,PercentFormatter
from paired import field,a,c
from continuous import modes
import adaptive_network as k
from verify import read
dest=Path(__file__).resolve().parents[1]/'figures';dest.mkdir(exist_ok=True)
dark='#183149';lg='#94a6b2';xt='#486274';teal='#00796e';amber='#bc521e';blue='#335b9a'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.6,'axes.labelsize':8.6,'axes.titlesize':9.25,
    'text.color':dark,'axes.labelcolor':dark,'axes.edgecolor':lg,'axes.spines.top':False,'axes.spines.right':False,
    'xtick.color':xt,'ytick.color':xt,'xtick.labelsize':8.2,'ytick.labelsize':8.2,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'legend.fontsize':7.9,'legend.frameon':False,'axes.titleweight':600,'lines.linewidth':1.4,'axes.axisbelow':True,
    'mathtext.fontset':'dejavusans','savefig.pad_inches':.03})
def finish(f,n):
    f.savefig(dest/(n+'.pdf'),bbox_inches='tight');plt.close(f)
def source(ax,title):
    ax.grid(axis='y',color='#dfe6e8',lw=.6);ax.set_title(title,loc='left',pad=8)
def pair():
    n=10;W=np.roll(np.eye(n),1,axis=0);L=np.eye(n)-.5*(W+W.T)
    kappa=np.ones(n);U=.001*np.random.default_rng(43).random(n)
    H,stage=field(kappa,L,U)
    G=np.linalg.inv((1+c)*np.eye(n)+L)
    site=U.argmin();p=1.001*U[site]/(c*G[site,site])
    plus=np.repeat([True,False],n);end,hist,z=stage(plus,-p*np.eye(n)[site],'largest')
    assert len(hist)==2*n and np.all(end!=plus)
    theta=np.pi/2-2*np.pi*(np.arange(n)-site)/n
    def coord(t,r):return np.c_[np.cos(t),np.sin(t)]*r
    x=coord(theta,1);zp=coord(theta+.127,1.57);zm=coord(theta-.127,1.57)
    f,aa=plt.subplots(1,4,figsize=(6.85,1.94),layout='constrained')
    for ax,count,title in zip(aa,[0,1,n,2*n],['Prepared','First rupture','10 switches','After release']):
        ax.plot(*np.vstack([x,x[0]]).T,color=dark,lw=1.25)
        g=plus.copy();g[hist[:count]]=False if count==1 else ~g[hist[:count]]
        for i in range(n):
            ax.plot(*np.array([zp[i],zm[i]]).T,color=lg,lw=1.45)
            for y,r,color in [(zp,i,amber),(zm,n+i,teal)]:
                if g[r]:ax.plot(*np.array([x[i],y[i]]).T,lw=2.0,c=color)
        ax.scatter(*x.T,s=13,c=dark,zorder=4)
        ax.scatter(*zp.T,s=13,marker='s',color=amber,zorder=3)
        ax.scatter(*zm.T,s=16,color=teal,zorder=3)
        if count in (0,1):ax.scatter(*x[site],s=72,facecolor='none',edgecolor=dark,lw=1.1,zorder=5)
        ax.text(0,.03,'%d +'%sum(g[:n]),ha='center',color=amber,weight=600)
        ax.text(0,-.38,'%d −'%sum(g[n:]),ha='center',color=teal,weight=600)
        ax.axis('off');ax.set_aspect('equal');ax.set_title(title,pad=5);ax.set(xlim=(-1.71,1.71),ylim=(-1.73,1.73))
    finish(f,'partners')
def scaling():
    raw=read('paired_scaling');use=read('useful_sites')
    f,aa=plt.subplots(1,3,figsize=(7.1,2.72),layout='constrained')
    for ax,title in zip(aa,['(a)  Optimal trigger','(b)  One fixed site','(c)  Useful sites']):
        source(ax,title)
    for nu,col,mark in [(.5,blue,'^'),(1.,teal,'o'),(2.,amber,'s')]:
        sub=[r for r in raw if r['kind']=='tree' and float(r['nu'])==nu]
        n=np.array([int(r['n']) for r in sub]);y=np.array([float(r['median']) for r in sub])
        x=np.array([float(r['scale']) for r in sub])*np.log(2)**(1/nu)
        aa[0].plot(n,x,c=col);aa[0].plot(n,y,linestyle='none',marker=mark,mfc='white',ms=4,mec=col,label=r'$\nu=$%g'%nu)
        r=next(r for r in use if int(r['n'])==1024 and r['kind']=='tree' and float(r['nu'])==nu)
        vals=np.array(list(map(int,r['hist'].split())));z=np.arange(1,13)
        aa[2].plot(z,(1-2**(-nu))**(z-1),lw=1.1,color=col)
        aa[2].plot(z,np.pad(np.cumsum(vals[::-1])[::-1]/vals.sum(),(0,12))[:12],linestyle='none',marker=mark,ms=3.8,mfc='white',mec=col)
    for kind,co,m in [('cycle',blue,'^'),('torus',teal,'o'),('tree',amber,'s')]:
        sub=[r for r in raw if r['kind']==kind and float(r['nu'])==1.]
        aa[1].plot(n,[float(r['site0_prob']) for r in sub],marker=m,ms=4,mfc='white',c=co,label=kind.title())
    for ax in aa[:2]:
        ax.set_xscale('log',base=2);ax.set_xticks([16,64,256,1024],['16','64','256','1024']);ax.set_xlabel('Backbone size $n$');ax.set_yscale('log')
    aa[0].set_ylabel('Median force');aa[0].legend(loc='lower left',handlelength=.85,borderaxespad=.15)
    aa[1].set_ylabel('Probability of exchange');aa[1].legend(loc='lower left',handlelength=1,borderaxespad=.1)
    aa[2].set_xticks([1,4,8,12]);aa[2].set(yscale='log',ylim=(.0008,1.25),ylabel=r'$\Pr(K_2\geq k)$',xlabel='Site count $k$')
    finish(f,'scaling')
def bridge():
    f,(b,a)=plt.subplots(1,2,figsize=(6.9,2.45),gridspec_kw={'width_ratios':[.95,1.5]},layout='constrained')
    t=np.arange(6)*np.pi/3
    for x,v in [(-1.52,1),(1.52,-1)]:
        pos=np.column_stack([x+v*np.cos(t),np.sin(t)])
        b.plot(*np.vstack([pos,pos[0]]).T,color=xt)
        b.scatter(*pos.T,color=teal if v==1 else blue,s=35,zorder=4)
        b.text(x,0,'Left' if v==1 else 'Right',ha='center',va='center')
    b.plot([-.52,.52],[0,0],color=amber,lw=2)
    b.scatter(-.52,0,s=135,facecolors='none',edgecolors=amber,zorder=5)
    b.text(0,.14,'$w$',ha='center',color=amber);b.text(-.48,-.38,'0',ha='center');b.text(.52,-.38,'6',ha='center')
    b.axis('off');b.set_aspect('equal');b.set_title('(a)  Two six-cycles',loc='left',pad=10)
    source(a,'(b)  Load thresholds by bridge weight')
    q=read('bridges');w=np.geomspace(.001,.25,500);g=55/126;l=26/45
    p=.004*(1+2*w*g)/(g*(1+w*g))
    y=np.maximum(p,(.02*(1+w*(g+l))/(w*g)-1/3)/l)
    for v,co,lab,tag,sym in [(y,blue,'All 12','P12','s'),(p,teal,'First 6','P1','o')]:
        a.plot(w,v,color=co,label=lab);a.plot([float(r['bridge']) for r in q],[float(r[tag]) for r in q],sym,ms=4.5,mfc='white',mec=co)
    a.set(xscale='log',yscale='log',xlabel='Bridge weight $w$',ylabel='Force');a.legend(loc='upper right')
    finish(f,'bridge')
def mixed():
    f=plt.figure(figsize=(7,4.7),layout='constrained')
    grid=f.add_gridspec(3,3,height_ratios=[1.25,.83,.85])
    p=k.build(566);st,_=k.relax(p,p.g0)
    for m,(deg,title) in enumerate([(None,'(a)  Original'),(0,'(b)  0°, 12 changes'),(60,'(c)  60°, 3 changes')]):
        ax=f.add_subplot(grid[0,m])
        g=st.g if deg is None else k.pulse(p,st,deg)[0].g
        for i,j,old,new in zip(p.i,p.j,st.g,g):
            if old or new:
                ax.plot(*p.A[[i,j]].T,color=teal if not old else (lg if new else amber),lw=1.12 if old and new else 1.95,ls='-' if new else (0,(1.6,1.3)))
        ax.scatter(*p.A.T,c=dark,s=12,zorder=2);ax.scatter(*p.A[p.ind],s=45,c=amber,edgecolors='white',lw=.7,zorder=3)
        ax.set_title(title,loc='left',pad=3);ax.set_aspect('equal');ax.axis('off');ax.margins(.06)
    ra=read('directions')
    for ix,field,title,lab in [(1,'onset','(d)  First entrance along a force ray','Force'),(2,'D','(e)  Net response to an endpoint pulse','Changed bonds')]:
        ax=f.add_subplot(grid[ix,:]);source(ax,title)
        ax.plot(range(360),[float(r[field]) for r in ra],color=teal if ix==1 else blue,drawstyle='steps-post')
        ax.set_xlim(0,360);ax.set_xticks(np.arange(0,361,45));ax.set_ylabel(lab)
        if ix==1:
            ax.axhline(.9,ls='--',lw=.9,c=amber);ax.set_xticklabels([]);ax.set_yticks([.4,.9,1.4])
        else:ax.set_xlabel('Angle of the applied force (degrees)');ax.set_yticks([0,4,8,12])
    finish(f,'mixed')
def protocols():
    f,axes=plt.subplots(1,3,figsize=(7.1,2.32),layout='constrained')
    for a,ttl in zip(axes,['(a)  Skipped formation','(b)  Transient rupture','(c)  Spoke response']):source(a,ttl)
    p=np.linspace(0,2,201);axes[0].plot(p,np.abs(1-p),c=dark);axes[0].axhline(.4,c=amber,ls='--')
    axes[0].axvspan(.6,1.4,color=teal,alpha=.1);axes[0].set(xlabel='Force',ylabel='Unbound distance')
    axes[0].plot([0,2],[1,1],'o',ms=4,c=dark)
    t=np.linspace(0,2,401);axes[1].plot(t,2/7+.6*(np.exp(-2*t)-np.exp(-7*t)),c=dark);axes[1].axhline(.5,c=amber,ls='--')
    axes[1].axhline(2/7,c=teal,ls=':');axes[1].set(xlabel='Time',ylabel='Intact distance')
    for kind,size,name,col,d in [('cycle',64,'Cycle',teal,'-'),('torus',8,'Torus',blue,'--')]:
        l,w=modes(kind,size,0);O=np.hypot(1.,.5*l);j=2+.5*l+O;i=2+.5*l-O;z=((1+l/2)/O-1)/2
        t=np.linspace(0,4,301);v=[w@((1+z)*(1-np.exp(-j*s))/j-z*(1-np.exp(-i*s))/i) for s in t]
        axes[2].plot(t,v/(w@(1./(1.5+l))/2),c=col,ls=d,label=name)
    axes[2].axhline(1,c=amber,ls=':',lw=1);axes[2].set(xlabel='Time',ylabel='Gain / static gain',ylim=(.65,1.12),xlim=(.25,4))
    axes[2].legend(loc='lower right')
    finish(f,'protocols')
def chain():
    f,a=plt.subplots(figsize=(7,1.66))
    trace=read('exchange_trace')
    for y,count,label in [(3,0,'Initial'),(2,1,'1 switch'),(1,6,'6 switches'),(0,10,'Final')]:
        r=next(r for r in trace if r['family']=='chain' and int(r['flips_so_far'])==count and r['phase']=='load')
        for i,flag in enumerate(r['mask']):
            if flag=='1':a.plot([i,i+1],[y,y],c=amber if i%2 else teal,lw=2.7)
        a.scatter(range(11),[y]*11,s=120,c=dark,zorder=4)
        for i in range(11):a.text(i,y,str(i),color='white',ha='center',va='center',size=7,zorder=6)
        a.text(-.45,y,label,ha='right',va='center',weight='bold')
    a.set(xlim=(-2.1,10.25),ylim=(-.42,3.42));a.axis('off');finish(f,'chain')
if __name__=='__main__':
    pair();scaling();bridge();mixed();protocols();chain()

