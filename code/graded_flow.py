"""Moving graded stars. Run from the reproduction root with Python 3.12.

Rows with n=10 represent an alternating sequence of four complete reversals,
each from the exact unloaded equilibrium of the previous mask. Full-coordinate
DOP853 independently monitors every leaf for the first such pulse. The larger
n=20 and n=40 examples use the exact branch reduction described below.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import csv
import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

BASE=Path(__file__).resolve().parents[1]
T=3.

def write(name,rows):
    with (BASE/'data'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def params(n):
    p=1/n**2
    m=n**3
    X=(T/4-1/math.sqrt(n))*p
    s=n*X/m
    delta=p/(2*n)
    return p,m,X,s,delta

def reversal(n,cmd,stroke,save_trace):
    p,m,X,s,d=params(n)
    # Reflect the coordinate system on negative strokes. The order of all
    # c_i reverses as well. x and leaf displacements use the reflected frame.
    X0=X/(1+s+X)
    x=-X0
    V=(p+4*m*s)/n
    vmin=p-n*(d+2*s)-2*s-2*m*s*(V+2*s)
    # The paper's sign and monotonicity estimates. Each old leaf speed is
    # bounded by 2s, so the two first-exit functions are increasing until
    # all contacts. Retention follows from the lower center barrier.
    assert vmin>2*s and X0>X-d/2 and 2*s<d/2
    assert p/4>m*s*(2*s+X) and V+2*s<1
    old=s*(1-X0)/(1+s)  # common offset of each surviving old leaf from -1
    total=m*old         # sum of signed offsets from the occupied references
    plus=0
    minus=m
    t=0.
    samples=[]
    events=[]
    switches=0.
    grid=0
    for j in range(2*m+1):
        N=plus+minus
        U=plus-minus
        a=n+s*N
        b=1+s
        # Linear motion of center x and summed offset total. Velocities
        # solve the homogeneous two-dimensional system on each branch.
        v=p-a*x+s*(U+total)
        w=-b*total+s*(N*x-U)
        gap=math.hypot(a-b,2*s*math.sqrt(N))
        fast=(a+b+gap)/2
        slow=a+b-fast
        vf=((a-slow)*v-s*w)/gap
        vs=v-vf
        wf=((b-slow)*w-N*s*v)/gap
        ws=w-wf
        def advance(h):
            f=-math.expm1(-fast*h)/fast
            g=-math.expm1(-slow*h)/slow
            xh=x+vf*f+vs*g
            th=total+wf*f+ws*g
            # Each surviving old offset less the occupied mean solves
            # a forced scalar equation with a constant right hand side.
            oh=th/N+(old-total/N)*math.exp(-b*h)-s*(1+U/N)*math.expm1(-b*h)/b
            return xh,th,oh
        def velocity(h):
            return vf*math.exp(-fast*h)+vs*math.exp(-slow*h)
        def center(index):
            if cmd>0:return -X+(2*index+1)*X/m
            return -(-X+(2*(m-1-index)+1)*X/m)
        if j<2*m:
            cp=center(plus) if plus<m else math.inf
            cm=center(m-minus) if minus else math.inf
            def margin(h):
                xx,_,oo=advance(h)
                return min(cp+d-xx,cm+d+oo-xx)
            assert margin(0)>0 and margin(T-t)<0
            h=brentq(margin,0,T-t,xtol=1e-15)
        else:
            h=T-t
        if save_trace:
            while grid<=1500 and grid*T/1500<=t+h+1.e-14:
                time=grid*T/1500
                u=min(max(time-t,0.),h)
                samples.append(dict(n=n,time=time,x_over_p=advance(u)[0]/p,
                                    velocity_over_p=velocity(u)/p,switched=j))
                grid+=1
        x, total, old=advance(h)
        t+=h
        if j==2*m:break
        if cp<cm+old:
            plus+=1
            ref=1
            c=cp
            pair=plus
        else:
            minus-=1
            total-=old
            ref=-1
            c=cm
            pair=m-minus
        cost=s*d*(1-ref*c)
        switches+=cost
        if n==10:
            events.append(dict(stroke=stroke,command=cmd,ordinal=j+1,time=t,
                sign=ref*cmd,pair=pair if cmd==1 else m+1-pair,x=cmd*x,cost=cost))
        last=t
        if not j:first=t
    assert plus==m and minus==0 and x>X-d/2 and last<T
    work=p*(x+X0)
    assert abs(switches/(2*m*s*d)-1)<2e-10
    return dict(n=n,m=m,M=2*m,p=p,T=T,stroke=stroke,command=cmd,first=first,last=last,
                switches=2*m,release_switches=0,minimum_speed_bound_over_p=vmin/p,
                x_release=cmd*x,work=work,loss=switches,loss_over_work=switches/work,
                Mh_over_p2=2*m*s*d*(1-X+X/m)/p**2,work_over_p2=work/p**2),events,samples

def independent(events,work,loss):
    # Full physical ODE, with one terminal guard over all 2,000 spokes.
    n=10
    p,m,X,s,d=params(n)
    X0=X/(1+s+X)
    u=np.repeat([1.,-1.],m)
    c=np.tile(-X+(2*np.arange(m)+1)*X/m,2)
    on=1-u*c-d
    off=1-u*c+d
    A=u<0
    Y=np.r_[-X0,(u-A*s*X0)/(1+s*A),0.]
    checks=[]
    def rhs(t,Y):
        springs=s*A*(Y[1:-1]-Y[0])
        dy=np.empty_like(Y)
        dy[0]=F-n*Y[0]+springs.sum()
        dy[1:-1]=u-Y[1:-1]-springs
        dy[-1]=dy[:-1]@dy[:-1]
        return dy
    def event(t,Y):
        g=np.abs(Y[1:-1]-Y[0])
        return np.where(A,off-g,g-on).min()
    event.terminal=True
    event.direction=-1
    t=0.
    i=0
    err=0.
    for F,end in [(p,T),(0.,T+28)]:
        while t<end:
            out=solve_ivp(rhs,(t,end),Y,events=event,method='DOP853',
                rtol=1e-12,atol=1e-14,max_step=.04 if F else .15)
            assert out.success
            Y=out.y[:,-1]
            t=out.t[-1]
            if not out.status:break
            g=np.abs(Y[1:-1]-Y[0])
            edge=np.argmin(np.where(A,off-g,g-on))
            row=events[i]
            assert F>0 and row['sign']==u[edge] and row['pair']==edge%m+1
            err=max(err,abs(row['time']-t))
            A[edge]=not A[edge]
            i+=1
        if F:loading_work=p*(Y[0]+X0)
    assert i==2*m and np.array_equal(A,u>0) and err<1.e-8
    target=np.r_[X0,(u+A*s*X0)/(1+s*A)]
    rest_error=np.linalg.norm(Y[:-1]-target)
    final_distances=np.abs(target[1:]-target[0])
    slack=np.min(np.where(A,off-final_distances,final_distances-on))
    assert math.sqrt(2)*rest_error<slack
    residual=abs(loading_work-Y[-1]-loss)
    assert residual<1.e-12 and abs(loading_work-work)<1.e-12
    return dict(n=n,switches=i,release_switches=0,max_time_shift=err,
                work=loading_work,viscous=Y[-1],loss=loss,balance_error=residual,
                rest_error=rest_error,min_rest_slack=slack)

def run():
    rows=[];all_events=[];traces=[]
    for n in (10,20,40):
        for i in range(4 if n==10 else 1):
            d,events,samples=reversal(n,(-1)**i,i+1,i==0)
            rows.append(d)
            all_events.extend(events)
            traces.extend(samples)
            print(d,flush=True)
            if n==10 and not i:
                audit=independent(events,d['work'],d['loss'])
                print(audit,flush=True)
                write('graded_audit',[audit])
    write('graded_runs',rows)
    write('graded_events',all_events)
    write('graded_trace',traces)
if __name__=='__main__':run()
