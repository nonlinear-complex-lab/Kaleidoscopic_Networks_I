"""Check the scalar star. Direct ODE integration, incoming first exits, and static tests."""
from pathlib import Path
import csv
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def save(name,rows):
    with (root/'data'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def trial(m,p,init,target,refs,records):
    n=2*m
    signs=np.repeat([1.,-1.],m)
    k=p/n
    b=np.linspace(.20,.25 if m==6 else .34,n)[np.random.default_rng(3801+m).permutation(n)]
    assert 1/m<min(b)<=max(b)<1/(2+p)-1/m-np.exp(-3.)
    def rest(a,f):
        x=(f+k*np.dot(signs,a)/(1+k))/(1+k*a.sum()/(1+k))
        return np.r_[x,(signs+k*a*x)/(1+k*a)]
    def margins(Y,a):
        return np.where(a,1+b*p-np.abs(Y[1:]-Y[0]),np.abs(Y[1:]-Y[0])-1+b*p)
    dest=signs==target
    for policy in ['first','last','worst']:
        a=signs==init; steps=0
        for f in [target*p,0.]:
            while True:
                g=margins(rest(a,f),a)
                if g.min()>=0:break
                eligible=np.flatnonzero(g<0)
                j={'first':eligible[0],'last':eligible[-1],'worst':g.argmin()}[policy]
                a[j]=not a[j];steps+=1
                assert steps<=n
        assert np.array_equal(a,dest) and steps==n*(init!=target)
    a=signs==init
    y=rest(a,0.);count=0
    trace=(m,p,init,target)==(12,.08,-1,1)
    if trace:records.append(dict(time=0.,index=-1,event='initial',x_over_p=y[0]/p,plus=m*int(init==1),minus=m*int(init==-1)))
    for start,end,f in [(0.,3.,target*p),(3.,31.,0.)]:
        t=start
        while t<end:
            def ode(t,Y):
                d=(Y[1:]-Y[0])*a*k
                return np.r_[f-Y[0]+d.sum(),signs-Y[1:]-d]
            def event(t,Y):return margins(Y,a).min()
            event.terminal=True;event.direction=-1
            sol=solve_ivp(ode,(t,end),y,events=event,rtol=2e-12,atol=2e-14,method='DOP853',max_step=.06 if start==0 else .35)
            assert sol.success
            if trace:
                refs.extend(dict(time=t0,x_over_p=x/p) for t0,x in zip(sol.t,sol.y[0]))
            t=sol.t[-1];y=sol.y[:,-1]
            if not sol.status:break
            j=margins(y,a).argmin();a[j]=not a[j];count+=1
            assert count<=n and abs(f)>0 and a[j]==dest[j]
            if trace:records.append(dict(time=t,index=j,event='bind' if a[j] else 'break',x_over_p=y[0]/p,plus=sum(a[:m]),minus=sum(a[m:])))
        assert np.array_equal(a,dest)
    err=np.max(abs(y-rest(a,0.)))
    assert err<1e-10 and count==steps
    h=k*((1+b*p)**2-(1-b*p)**2)/4
    return dict(m=m,p=p,initial=init,target=target,S_flow=count,S_each_static=steps,rest_error=err,min_h=min(h),sum_h_over_p2=sum(h)/p**2)
if __name__=='__main__':
    refs=[];ev=[]
    runs=[trial(m,p,i,j,refs,ev) for m in (6,12,24,48,96) for p in (.1,.08,.01,.001) for i in (-1,1) for j in (-1,1)]
    save('reversal',runs);save('reversal_trace',refs);save('reversal_events',ev)
    print(len(runs),max(r['rest_error'] for r in runs),ev[1]['time'],ev[-1]['time'])
    ink,green,orange,grey='#173449','#007869','#ba4829','#557085'
    mpl.rcParams.update({'pdf.fonttype':42,'font.size':9.2,'axes.titlesize':10.4,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':grey,'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':8.7,'ytick.labelsize':8.7})
    fig,(a,b,c)=plt.subplots(1,3,figsize=(8.75,2.38),gridspec_kw=dict(wspace=.39))
    for ax,title in zip([a,b,c],['a   Driven center','b   Replacing the spokes','c   Cost per switch']):
        ax.set_title(title,loc='left',weight='bold',pad=9);ax.grid(axis='y',lw=.55,color='#e1e8ec');ax.set_axisbelow(True)
    a.axvspan(ev[1]['time'],ev[-1]['time'],color='#d9eee8')
    a.plot([d['time'] for d in refs],[d['x_over_p'] for d in refs],lw=1.75,color=ink)
    a.axvline(3,color=grey,ls='--',lw=1);a.text(3.23,1.19,'Release',size=8.8,color=grey)
    a.set(xlim=(0,6),ylim=(-.56,1.55),xlabel='Time',ylabel=r'Position $x/p$',xticks=[0,1,2,3,4,5,6])
    a.text(.13,1.19,'Switches',color=green,size=8.8)
    for key,col,lab in [('plus',green,'New'),('minus',orange,'Old')]:
        b.step([d['time'] for d in ev]+[1.52],[d[key] for d in ev]+[ev[-1][key]],lw=1.65,color=col,where='post')
    b.set(xlim=(1.08,1.58),ylim=(-.5,12.5),yticks=[0,3,6,9,12],xlabel='Time',ylabel='Occupied spokes')
    b.text(1.10,3.1,'New',color=green);b.text(1.10,9.8,'Old',color=orange)
    n=np.array([12,24,48,96,192])
    c.loglog(n,.75/n,'--',color=ink,lw=1.6,label='Work bound')
    c.loglog(n,[d['min_h']/d['p']**2 for d in runs if d['initial']==-1 and d['target']==1 and d['p']==.08],'o-',color=green,lw=1.4,ms=4,label='Star')
    c.set_xticks(n,labels=n);c.set_xlabel('Spokes changed per pulse');c.set_ylabel(r'$h_*/p^2$')
    c.xaxis.set_minor_locator(mpl.ticker.NullLocator());c.legend(frameon=False,fontsize=8.3,loc='upper right',handlelength=1.2,borderpad=0)
    c.set_ylim(.0008,.14)
    fig.savefig(root/'figures'/'reversal.pdf',bbox_inches='tight',pad_inches=.025)
