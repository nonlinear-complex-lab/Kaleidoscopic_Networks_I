"""Exact (finite combinatorial) sweeps versus exhaustive closed-state search.
All linear algebra uses float64. The per-state thresholds are not rounded.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from itertools import product
import numpy as np
from paired import save,substrate
def system(Lap,k,L,U,site):
    n=len(k); c=.5 if L==1 else 4/7; a=c/(1+c)
    def parts(t):
        H=Lap+np.diag(k*(1+c*(t!=1)))
        source=k*(a*(t==1)+2*c*(t==2))
        threshold=np.where(t==0,U/c,a-.1)
        return H,source,threshold
    def critical(t):
        H,b,h=parts(t)
        y,v=np.linalg.solve(H,np.column_stack([b,np.eye(n)[site]])).T
        assert np.all(v>0)
        return np.where(t<L,(h-y)/v,np.inf)
    def closure(p,rule):
        t=np.zeros(n,int)
        while np.any(t<L):
            H,b,h=parts(t);b[site]+=p
            # Use the original scalar equations for mobile states.
            rhs=k*c*(1-t)
            rhs[site]-=p
            x=np.linalg.solve(H,rhs)
            act=np.flatnonzero((t<L)&(a-x>h))
            if not len(act):break
            t[act if rule=='parallel' else (act[0] if rule=='first' else act[-1])]+=1
        return t
    def sweep():
        t=np.zeros(n,int);p=[];ids=[]
        for ix in range(L*n):
            q=critical(t);j=np.argmin(q)
            ids.append(j);p.append(q[j]);t[j]+=1
        return np.maximum.accumulate(p),ids
    return critical,closure,sweep
def exhaustive():
    rows=[]
    for L,n in [(1,9),(2,6)]:
        for rep in range(20):
            rng=np.random.default_rng(4100+100*L+rep)
            W=np.zeros((n,n))
            for i in range(n):
                W[i,(i+1)%n]=rng.uniform(.04,.25)
                W[i,(i+2)%n]=rng.uniform(.01,.1)
            W+=W.T.copy()
            lap=np.diag(W.sum(1))-W;k=rng.uniform(1,2,n)
            U=rng.uniform(.0001,[.001,.02,.065,.009][rep%4],n)
            cap=np.inf if L==1 else .05
            crit,closure,sweep=system(lap,k,L,U,rep%n)
            vals=-np.inf*np.ones(n*L)
            for t in product(range(L+1),repeat=n):
                r=sum(t)
                if r==L*n:continue
                vals[r]=max(vals[r],crit(np.array(t)).min())
            raw=np.maximum.accumulate(vals)
            v,ids=sweep()
            x,y=np.minimum(cap,v),np.minimum(cap,raw)
            assert np.allclose(x,y,atol=2e-11,rtol=2e-10)
            tested=0
            pos=np.unique(x[x<cap])
            # Test an interior point of every reachable constant-load interval.
            for l,r in zip(np.r_[0,pos],np.r_[pos,cap]):
                if r-l<1e-11:continue
                p=(r+l)/2 if np.isfinite(r) else 1.1*l+.001
                t=np.bincount(ids[:int(np.sum(v<p))],minlength=n)
                for pr in ['first','last','parallel']:
                    assert np.array_equal(closure(p,pr),t)
                tested+=1
            rows.append(dict(max_level=L,n=n,rep=rep,patterns=(L+1)**n,reachable_plateaus=len(pos),
                tested_intervals=tested,max_abs_error=max(abs(x-y)),max_rel_error=max(abs(x-y)/x),
                first=v[0],last_censored=x[-1],censored=int(v[-1]>=cap)))
    save('barrier_checks',rows)
    print('closed-set vs greedy:',len(rows),sum(t['patterns'] for t in rows),sum(t['tested_intervals'] for t in rows),
          max(t['max_abs_error'] for t in rows),max(t['max_rel_error'] for t in rows))
def bridge():
    rows=[]
    for w in [.001,.003,.01,.03,.1,.25]:
        n=12;W=np.zeros((n,n))
        for offset in (0,6):
            for i in range(6):W[offset+i,offset+(i+1)%6]=.5
        W[0,6]=w;W+=W.T.copy();lap=np.diag(W.sum(1))-W
        k=np.ones(n)
        U=np.full(n,.01);U[0]=.002
        crit,cl,sw=system(lap,k,1,U,0);P,ids=sw()
        assert np.array_equal(cl(P[0]*.9999,'first'),np.zeros(n))
        assert np.all(cl(P[-1]*1.0001,'first')==1)
        rows.append(dict(bridge=w,P1=P[0],P6=P[5],P7=P[6],P12=P[-1],ratio=P[-1]/P[0],
                         order=' '.join(map(str,ids))))
    save('bridges',rows)
    for r in rows:print(r)
def count():
    rows=[]
    for geom in ('cycle','torus','tree'):
        for L in (4,8,16,32):
            n=L*L;_,_,G=substrate(geom,L);diag=G.diagonal()
            for nu in [.5,1.,2.]:
                lam=2.;r=lam**nu
                rng=np.random.default_rng(91487+10*n+int(2*nu))
                counts=[]
                for z in range(64):
                    T=rng.random((256,n))**(1/nu)/diag
                    K=(T<lam*T.min(1)[:,None]).sum(1)
                    if z==0 and n<=64:
                        for t,b in zip(T[:10],K[:10]):
                            assert ((t*diag)[:,None]<lam*t.min()*G).any(0).sum()==b
                    counts.extend(K)
                vals=np.asarray(counts);hist=np.bincount(vals,minlength=10)
                rows.append(dict(kind=geom,n=n,nu=nu,replicates=len(vals),mean=vals.mean(),se=vals.std(ddof=1)/np.sqrt(len(vals)),
                                 limit=r,mean_truncated=r*(1-(1-1/r)**n) if geom!='tree' else '',
                                 tv_bound=np.prod(1-(diag/diag.max())**nu/r),
                                 p1=(vals==1).mean(),hist=' '.join(map(str,hist[1:]))))
    save('useful_sites',rows)
    print('largest abs difference of mean vs limit n=1024',max(abs(r['mean']-r['limit']) for r in rows if r['n']==1024))
if __name__=='__main__':exhaustive();bridge();count()

