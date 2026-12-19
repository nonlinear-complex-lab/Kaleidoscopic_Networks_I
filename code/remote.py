"""Root pulses in a complete binary tree with two candidate spokes per terminal.
Run python code/remote.py. Matrices include every site. Symmetric ties are batched.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq


def experiment(m):
    p,T=.1,3.
    N=2*m-1
    w=2*N**2
    H=np.eye(N+2*m)
    for i in range(1,N):
        j=(i-1)//2
        H[i,i]+=w; H[j,j]+=w; H[i,j]=H[j,i]=-w
    ports=np.tile(np.arange(N-m,N),2)
    tips=np.arange(N,N+2*m)
    sign=np.repeat([1.,-1.],m)
    anchor=np.r_[np.zeros(N),sign]
    lam,V=np.linalg.eigh(H[:N,:N])
    gain=V@(-np.expm1(-lam*T)*V[0]/lam)
    gamma=gain[ports].min()
    assert gamma>0 and np.ptp(gain[ports])<1.e-11
    b=gamma/2
    k=p*gamma/16
    on,off=1-b*p,1+b*p
    h=k*b*p
    def fixed(mask,f):
        B=H.copy(); y=anchor.copy(); y[0]+=f
        for i,j in zip(ports[mask],tips[mask]):
            B[i,i]+=k; B[j,j]+=k; B[i,j]=B[j,i]=-k
        return B,np.linalg.solve(B,y)
    def gap(X):return sign*(X[tips]-X[ports])
    def margin(X,mask):return np.where(mask,off-gap(X),gap(X)-on)
    def stage(X,mask,f,dt):
        t=0.; stop=T if f else np.inf
        events=[];loss=0.
        while t<stop:
            B,Y=fixed(mask,f)
            assert min(gap(Y))>.5 and np.linalg.norm(X-Y)<.3
            # The norm contracts on the branch. Hence orientations are fixed.
            lam,V=np.linalg.eigh(B)
            v=V.T@(X-Y); W=V*v
            G=(sign*np.where(mask,-1,1))[:,None]*(W[tips]-W[ports])
            c=margin(Y,mask)
            end=stop-t; span=min(end,32.)
            if end>span:assert c.min()>np.sqrt(2)*np.exp(-span)*np.linalg.norm(v)
            tt=np.linspace(0.,span,int(np.ceil(span/dt))+1)
            g=np.exp(-np.outer(tt,lam))@G.T+c
            bad=np.flatnonzero(g.min(axis=1)<0)
            if len(bad):
                j=bad[0]
                assert j>0
                # One representative per sign. All m members are equivalent.
                roots=[(brentq(lambda u:c[a]+G[a]@np.exp(-lam*u),
                               tt[j-1],tt[j],xtol=1.e-14),a)
                       for a in (0,m) if g[j,a]<0]
                end,a=min(roots)
            z=np.exp(-lam*end)
            X=Y+W@z
            loss+=.5*(lam*(-np.expm1(-2*lam*end)))@(v*v)
            t+=end
            if not len(bad):break
            batch=sign==sign[a]
            errs=margin(X,mask)
            assert max(abs(errs[batch]))<1.e-11 and min(errs[~batch])>0
            assert min(G[batch]@(lam*z))>0
            events.append((t,int(sign[a]),m))
            mask[batch]=~mask[batch]
            assert len(events)<=2
        return X,events,loss
    def run(dt):
        mask=sign<0
        _,X=fixed(mask,0.)
        results=[]
        for command in (1,1,-1,-1):
            target=sign==command; f=p*command
            changes=(mask!=target).sum()
            assert margin(X,mask).min()>0
            Y,a,l=stage(X,mask,f,dt)
            assert np.array_equal(mask,target)
            Z,u,r=stage(Y,mask,0.,dt)
            assert not u and np.array_equal(mask,target) and margin(Z,mask).min()>0
            assert sum(z[2] for z in a)==changes
            # Unloaded endpoint energies coincide by reflection.
            err=abs(f*(Y[0]-X[0])-l-r-changes*h)
            assert err<1.e-10
            results.append((a,err))
            X=Z
        return results
    coarse=run(.025); fine=run(.0125)
    for (a,_),(batches,_) in zip(coarse,fine):
        assert [z[1:] for z in a]==[z[1:] for z in batches]
    times=[a[0] for ev,_ in fine for a in ev]
    drift=max(abs(a[0]-u[0]) for (ev,_),(ev0,_) in zip(coarse,fine)
              for a,u in zip(ev,ev0))
    assert len(times)==4 and drift<1.e-9
    return dict(m=m,N=N,vertices=N+2*m,max_degree=3,distance=int(np.log2(m)),w=w,
                p=p,T=T,gamma=gamma,b=b,alpha=gamma/16,k=k,h_min=h,
                switches_per_reversal=2*m,switches_on_repeat=0,switches_after_release=0,
                total_switches=4*m,batches_per_reversal=2,
                first_positive=times[0],last_positive=times[1],
                first_negative=times[2],last_negative=times[3],
                max_time_shift=drift,max_energy_residual=max(z[1] for z in fine))


if __name__=='__main__':
    data=Path(__file__).resolve().parents[1]/'data'
    data.mkdir(exist_ok=True)
    rows=[experiment(m) for m in (4,8,16,32)]
    with (data/'remote.csv').open('w',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    for row in rows:print(row)
