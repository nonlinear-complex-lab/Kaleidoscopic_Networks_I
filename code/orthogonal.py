"""Independent full-matrix tests for simultaneous ternary point commands.

We enumerate counts of the six pairs (initial bit, requested sign). Permutations
of the labels together with the same permutation of the coordinate axes give
exactly equivalent experiments. Each row is one representative. The equilibrium
simulations test two sequential orders on that representative.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import csv
from functools import lru_cache
from itertools import product
from math import factorial, prod, log
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

OUT=Path(__file__).resolve().parents[1]/'data'
PAIRS=list(product((0,1),(-1,0,1)))

def counts(k,n=6):
    if n==1:
        yield (k,)
    else:
        for i in range(k+1):
            for rest in counts(k-i,n-1):
                yield (i,)+rest

def experiment(k,scale):
    r=1./(k*scale)
    T=log(scale)
    on=1-r+14*k*r*r
    off=1-14*k*r*r
    U=np.eye(k)
    rhs=np.vstack((np.zeros(k),U/r))

    @lru_cache(None)
    def spectral(key):
        A=np.asarray(key,dtype=float)
        H=np.diag(np.r_[1+r*A.sum(),1/r+r*A])
        H[0,1:]=H[1:,0]=-r*A
        return np.linalg.eigh(H)

    def equilibrium(A,F):
        # Eliminate the leaves before the scalar solve for the center.
        c=r*A/(1+r*r)
        x=(F+c)/(1+c.sum())
        z=(U+(r*r*A)[:,None]*x)/(1+r*r*A[:,None])
        target=np.vstack((x,z))
        return target

    def test(X,A):
        D=np.linalg.norm(X[...,1:,:]-X[...,0:1,:],axis=-1)
        return np.where(A,D-off,on-D)

    def steps(A,F,reverse):
        A=A.copy()
        record=[]
        for load in (F,np.zeros(k)):
            n=0
            while True:
                eligible=np.flatnonzero(test(equilibrium(A,load),A)>0.)
                if not len(eligible): break
                A[eligible[-1 if reverse else 0]]^=True
                n+=1
                assert n<=2*k
            record.append(n)
        return A,record

    def flow(A,F,dt):
        A=A.copy()
        X=equilibrium(A,np.zeros(k))
        tol=1.e-8*r
        assert test(X,A).max()<-tol
        events=[]
        for start,stop,load in ((0.,T,F),(T,T+14.,np.zeros(k))):
            t=start
            while t<stop:
                E,V=spectral(tuple(A))
                R=rhs.copy()
                R[0]=load
                target=V@((V.T@R)/E[:,None])
                Z=V.T@(X-target)
                def at(s):
                    return target+V@(np.exp(-np.asarray(s)[...,None,None]*E[:,None])*Z)
                grid=np.linspace(0.,stop-t,int(np.ceil((stop-t)/dt))+1)
                violation=test(at(grid),A)
                assert violation[0].max() < -tol
                bad=np.flatnonzero(violation.max(axis=1)>0.)
                if not len(bad):
                    X=at(stop-t)
                    break
                j=bad[0]
                root=brentq(lambda s: test(at(s),A).max(),grid[j-1],grid[j],xtol=1.e-14)
                X=at(root)
                v=V@((-E*np.exp(-E*root))[:,None]*Z)
                rate=(2*A-1)*np.sum((X[1:]-X[0])*(v[1:]-v[0]),axis=1)
                batch=np.flatnonzero(test(X,A)>-tol)
                assert len(batch)>0 and rate[batch].min()>0.
                t+=root
                events.append((t,tuple(batch)))
                A[batch]^=True
                assert len(events)<=2*k
        end=equilibrium(A,np.zeros(k))
        assert np.sqrt(2)*np.linalg.norm(X-end)<-test(end,A).max()
        return A,events

    rows=[]
    for signature in counts(k):
        pairs=[p for p,n in zip(PAIRS,signature) for _ in range(n)]
        A=np.array([p[0] for p in pairs],dtype=bool)
        S=np.array([p[1] for p in pairs],dtype=int)
        F=r*S
        target=np.where(S==0,A,S>0)
        changes=int((A!=target).sum())
        for reverse in (False,True):
            B,events=steps(A,F,reverse)
            assert np.array_equal(B,target) and events==[changes,0]
        C,first=flow(A,F,.10)
        D,last=flow(A,F,.05)
        assert np.array_equal(C,target) and np.array_equal(D,target)
        assert [e[1] for e in first]==[e[1] for e in last]
        assert sum(len(e[1]) for e in last)==changes
        assert not last or last[-1][0]<T
        error=max([abs(j[0]-l[0]) for j,l in zip(first,last)]+[0.])
        rows.append(dict(k=k,scale=scale,r=r,T=T,multiplicities=' '.join(map(str,signature)),
                         weight=factorial(k)//prod(factorial(i) for i in signature),
                         initial=''.join(str(int(x)) for x in A),
                         command=''.join('-0+'[x+1] for x in S),
                         final=''.join(str(int(x)) for x in target),
                         q=int(np.count_nonzero(S)),switches=changes,batches=len(last),
                         times=' '.join('%.12g'%e[0] for e in last),time_error=error,
                         h_over_half_r2=r*(off**2-on**2)/(2*r*r)))
    assert sum(z['weight'] for z in rows)==6**k
    print(k,scale,len(rows),sum(z['switches'] for z in rows),max(z['time_error'] for z in rows))
    return rows

if __name__=='__main__':
    rows=[]
    for k in (2,4,8):
        for scale in (64,1024):
            rows.extend(experiment(k,scale))
    OUT.mkdir(exist_ok=True)
    with (OUT/'orthogonal.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
