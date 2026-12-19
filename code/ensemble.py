"""Rest-to-rest continuous pulses on the original 300 graph preparations.

Run python code/ensemble.py. KN_WORKERS optionally limits worker count
(default six). Each graph is restarted from its original preparation for
each amplitude. Within one amplitude, the graph after unloading becomes
the starting graph for the next pulse. Directions are iid and uniform
on the 24 equally spaced angles beginning at zero.

The two output batches separate amplitudes .60, .90, 1.20 from the 22
additional grid points. See ens_statistics.py for the censoring bounds
and ens_validate.py for the temporal resolution checks. This program
performs numerical event detection, not interval arithmetic.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import csv,time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.optimize import brentq
from mixed import make_graph,FAMILIES,SIZES,vec_mask
import adaptive_network as net
OUT=Path(__file__).resolve().parents[1]/'data'
OUT.mkdir(exist_ok=True)
CAP=128
ANGLE=np.array([net.direction(i) for i in range(0,360,15)])
def solver(p,h=.025,angles=ANGLE):
    site=p.ind
    n=len(p.K)
    tgrid=np.arange(h,4.+h*.5,h)
    tgrid2=np.arange(h,28+h*.5,h)
    I=np.eye(n)
    @lru_cache(256)
    def spec(key):
        g=np.frombuffer(key,bool)
        H=net.stiffness(p,g)
        lam,V=np.linalg.eigh(H)
        Ye=np.linalg.solve(H,np.column_stack([p.K[:,None]*p.A,I[:,site]]))
        E=V[p.i]-V[p.j]
        return g,lam,V,Ye[:,:2],Ye[:,2],E,np.where(g,p.off,p.on),np.where(g,1.,-1.)
    def advance(key,x,F,dur):
        # Between switches X(t)=Y+V diag(exp(-lambda*t)) A. If Y itself
        # is valid, sqrt(2)||A||_F exp(-lambda_min*t) bounds every edge
        # length deviation, so a strict margin excludes subsequent events.
        # Otherwise propagation continues to the end of the stage.

        seq=0
        while dur>1e-12:
            g,lam,V,Z,m,E,r,s=spec(key)
            y=Z+m[:,None]*F
            D=y[p.i]-y[p.j]
            A=V.T@(x-y)
            end=dur
            slack=(s*(r-np.sqrt((D**2).sum(1)))).min()
            if slack>0:
                u=1.414213562374*np.linalg.norm(A)/slack
                if u<=1:return key,seq,y+V@(np.exp(-dur*lam)[:,None]*A)
                end=min(end,np.log(u)/lam[0]+1.e-9)
            # Bracket on the exact spectral solution. After one time unit
            # of a fixed-graph segment, use step h*(1+t)/2. Recompute the
            # segment from the first polished root in the earliest bracket.
            k=0.;step=h; times=[]
            while k<end:
                k=min(k+step,end);times.append(k)
                if k>=1:step=h*(.5+.5*k)
            t=np.asarray(times)
            exp=np.exp(-t[:,None]*lam)
            a=exp@(A[:,0,None]*E.T)+D[:,0]
            b=exp@(A[:,1,None]*E.T)+D[:,1]
            pos=(s*(a*a+b*b-r*r)>0.)
            ids=np.flatnonzero(pos.any(axis=1))
            if len(ids)==0:return key,seq,y+V@(np.exp(-dur*lam)[:,None]*A)
            j=ids[0];left=t[j-1] if j else 0.
            candidates=[]
            for e in np.flatnonzero(pos[j]):
                def score(u):
                    d=D[e]+(E[e]*np.exp(-lam*u))@A
                    return d@d-r[e]**2
                candidates.append((brentq(score,left,t[j],xtol=1.e-13),e))
            ts,e=min(candidates)
            x=y+V@(np.exp(-ts*lam)[:,None]*A)
            gnew=g.copy();gnew[e]=~gnew[e];key=gnew.tobytes()
            dur-=ts;seq+=1
            assert seq<512
        return key,seq,x
    def run(key,amp):
        g,lam,V,Z,m,E,r,s=spec(key)
        # All points of one angular menu share the same fixed-graph Green column.
        # Until the first switching event each edge moves along the force direction.
        # Test the two endpoints of the gain interval plus the inward minimizer.
        G=V[site]/lam
        gain=(1-np.exp(-tgrid[:,None]*lam))@(G[:,None]*E.T)
        slack=(s*(r-np.linalg.norm(Z[p.i]-Z[p.j],axis=1))).min()
        assert slack>0
        bound=np.sqrt(2.)*np.linalg.norm(m)*amp/slack
        stop=max(1,int(np.log(max(bound,1))/lam[0]/h)+1)
        gain2=np.exp(-tgrid2[:stop,None]*lam)@((G*(1.-np.exp(-4*lam)))[:,None]*E.T)
        L=np.minimum(np.minimum(gain.min(0),gain2.min(0)),0)*amp
        U=np.maximum(np.maximum(gain.max(0),gain2.max(0)),0)*amp
        d=Z[p.i]-Z[p.j];X=angles@d.T
        B=(d*d).sum(1)-r*r
        point=np.clip(-X,L,U)
        test=np.where(g,B+np.maximum(L*(L+2*X),U*(U+2*X)),-B-point*(point+2*X))
        vals=[]
        for a in range(len(angles)):
            if test[a].max()<-1.e-8:
                vals.append((key,0));continue
            mid,s1,x=advance(key,Z,amp*angles[a],4.)
            final,s2,x=advance(mid,x,np.zeros(2),28.)
            g,lam0,V0,Y,m0,E0,r0,s0=spec(final)
            assert (s0*(r0-np.linalg.norm(Y[p.i]-Y[p.j],axis=1))).min()>np.sqrt(2.)*np.linalg.norm(x-Y)
            vals.append((final,s1+s2))
        return vals
    return run

def enumerate_kernel(run,initial,amp,cap=CAP):
    # Deterministic breadth-first order; the cap counts processed masks,
    # not distinct successors. One row contains the target and total number
    # of events (including release and relaxation) for all menu directions.
    keys=[initial];idx={initial:0};J=[];S=[]
    for k,key in enumerate(keys):
        if k>=cap:break
        j=[];s=[]
        for target,activity in run(key,amp):
            if target not in idx:idx[target]=len(keys);keys.append(target)
            j.append(idx[target]);s.append(activity)
        J.append(j);S.append(s)
    D=np.array(J);S=np.array(S)
    q=D.shape[1]
    n=len(J);C=np.stack([np.bincount(row,minlength=len(keys))[:n] for row in D])
    # C omits transitions to discovered but unprocessed masks. The row
    # deficit is therefore the probability of exiting the explored set.
    nc,comp=connected_components(C,directed=True,connection='strong')
    closed=np.zeros(n,bool);classes=[]
    for k in range(nc):
        g=np.flatnonzero(comp==k)
        if C[g][:,g].sum()==q*len(g):closed[g]=True;classes.append(g)
    # Kill trajectories at the first exit or the first identified closed
    # class. The visit vector for the remaining states solves (I-Q)^T v=e0.
    trans=np.flatnonzero(~closed)
    weights=np.zeros(n);weights[0]=1.
    if len(trans):
        F=np.eye(len(trans))-C[trans][:,trans]/q
        visits=np.linalg.solve(F.T,weights[trans])
        weights+=visits@(C[trans]/q)
    frozen=[];active=0.;meanS=0.
    # A closed singleton may still switch during a pulse. Only a row with
    # zero events in every direction is called frozen. In each active class
    # the stationary average gives the long-run mean even for periodic chains.
    for g in classes:
        w=weights[g].sum()
        if len(g)==1 and S[g[0]].max()==0:
            frozen.append((vec_mask(np.frombuffer(keys[g[0]],bool)),w))
        else:
            active+=w
            A=C[g][:,g].T/q-np.eye(len(g));A[-1]=1.
            stat=np.linalg.solve(A,np.eye(len(g))[:,-1])
            meanS+=w*(stat@S[g].mean(1))
    freeze=sum(v for _,v in frozen)
    assert freeze+active<1.00000001 and min(freeze,active)>-1.e-10
    unresolved=max(0.,1.-freeze-active) if len(keys)>n else 0.
    assert abs(freeze+active+unresolved-1)<1.e-8
    return dict(processed=n,found=len(keys),complete=int(n==len(keys)),closed=len(classes),
                n_frozen=len(frozen),frozen=freeze,active=active,unknown=unresolved,
                mean_S_known=meanS,first_S=S[0].mean()),frozen

def task(job):
    b,j,s,grid,h=job
    seed=b*10000+j*1000+s
    p=make_graph(FAMILIES[j],*SIZES[b],seed)
    z=net.relax(p,p.g0)[0]
    run=solver(p,h)
    results=[]
    for amp in grid:
        rec=dict(N=len(p.K),family=FAMILIES[j],seed=seed,amp=amp)
        row,frozen=enumerate_kernel(run,z.g.tobytes(),amp)
        results.append((dict(**rec,**row),[dict(**rec,mask=m,weight=w) for m,w in frozen]))
    return results
def main(grid,tag='',h=.025):
    jobs=[(b,j,s,grid,h) for s in range(50) for b in range(2) for j in range(3)]
    t=time.time()
    with (OUT/('ens_summary'+tag+'.csv')).open('w',newline='') as out1,(OUT/('ens_frozen'+tag+'.csv')).open('w',newline='') as out2,ProcessPoolExecutor(max_workers=min(6,int(os.environ.get('KN_WORKERS','6')))) as pool:
        w1=None;w2=csv.DictWriter(out2,fieldnames=['N','family','seed','amp','mask','weight']);w2.writeheader()
        for count,rows in enumerate(pool.map(task,jobs),1):
            for row,frozen in rows:
                if w1 is None:w1=csv.DictWriter(out1,fieldnames=row.keys());w1.writeheader()
                w1.writerow(row);w2.writerows(frozen)
            out1.flush();out2.flush()
            if count%6==0:print(count,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    main([.6,.9,1.2])
    main([i/20 for i in range(6,31) if i not in (12,18,24)],'_extra')
