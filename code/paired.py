"""Direct 3n-variable switching tests, order checks, and disorder ensembles.
No reduced eligibility or propagation formula is used in the full dynamics.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import solve
OUT=Path(__file__).resolve().parents[1]/'data'
OUT.mkdir(exist_ok=True)
a=4/11
c=4/7
width=.001
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def substrate(kind,L,rep=0):
    n=L**2;rng=np.random.default_rng(31731+n*100+rep)
    W=np.zeros((n,n));k=np.ones(n)
    def add(i,j,w):W[i,j]=W[j,i]=w
    if kind=='cycle':
        for i in range(n):add(i,(i+1)%n,.5)
    if kind=='torus':
        for i in range(n):
            add(i,(i+L)%n,.25);add(i,(i//L)*L+(i+1)%L,.25)
    if kind=='tree':
        k=rng.uniform(1,2,n)
        for i in range(1,n):add((i-1)//2,i,rng.uniform(.12,.30))
    assert (W.sum(1)<=k+1e-12).all() and (W.sum(1)>0).all()
    lap=np.diag(W.sum(1))-W
    G=solve(lap+np.diag((1+c)*k),np.eye(n),assume_a='pos')
    ii,jj=np.where(W>0)
    assert (c*a*G[ii,jj]*k[jj]).min()>width
    return k,lap,G
def field(k,Lap,U):
    n=len(k)
    # order x, z+, z-. The vector y of switchable bond flags is (+ then -)
    K=np.diag(k);Z=np.zeros((n,n))
    H0=np.block([[K+Lap,Z,Z],[Z,1.5*K,-.5*K],[Z,-.5*K,1.5*K]])
    i=np.tile(np.arange(n),2);j=n+np.arange(2*n)
    off=np.r_[a+U,np.full(n,1.3)];on=np.repeat([.25,1.1],n)
    w=np.tile(k,2);h=w*(off**2-on**2)/4;J=w*(off**2+on**2)/4
    def H(y):
        V=H0.copy();b=i[y];d=j[y];wt=w[y]
        np.add.at(V,(b,b),wt);V[d,d]+=wt;V[b,d]-=wt;V[d,b]-=wt
        return V
    def stage(flags,force,mode):
        g=flags.copy();rhs=np.r_[force,2*k,-2*k];trace=[]
        prev=np.inf
        while True:
            z=solve(H(g),rhs,assume_a='pos',check_finite=False)
            E=-.5*(rhs@z)-J[g].sum()
            if trace:assert prev-E>=h[trace[-1]]-1.e-10
            dist=np.abs(z[j]-z[i])
            violation=w*np.where(g,dist**2-off**2,on**2-dist**2)
            el=np.where(violation>0)[0]
            if not len(el):return g,trace,z
            e=violation.argmax() if mode=='largest' else el[0 if mode=='first' else -1]
            g[e]=~g[e];trace.append(int(e));prev=E
            assert len(trace)<=4*n and not np.any(g[:n]&g[n:])
    return H,stage
def fullcheck():
    rows=[]
    for kind in ['cycle','torus','tree']:
        for L in [3,4,6,8]:
            n=L*L
            for rep in range(8):
                k,Lap,G=substrate(kind,L,rep)
                U=width*np.random.default_rng(63000+n*100+rep).random(n)
                rho=U/(c*G.diagonal());hit=rho.argmin();p0=rho.min()
                H,stage=field(k,Lap,U)
                minus=np.repeat([False,True],n);plus=~minus
                empty=np.zeros(2*n,dtype=bool);zero=np.zeros(n)
                force=p0*np.eye(n)[hit]
                lam0=np.linalg.eigvalsh(H(minus));lam1=np.linalg.eigvalsh(H(plus))
                err=np.max(np.abs(lam0-lam1))
                assert err<1.e-10 and lam0.min()>=1.-1.e-10
                for pr in ['largest','first','last']:
                    g,t,z=stage(minus,zero,pr)
                    assert not t and np.allclose(z[:n],-a)
                    for load,target in [(4*k,empty),(k,plus)]:
                        g,t,z=stage(g,load,pr)
                        assert len(t)==n and np.array_equal(g,target)
                    g,t,z=stage(g,zero,pr)
                    assert not t and np.allclose(z[:n],a)
                    lo,tlo,_=stage(g,-.999*force,pr)
                    up,tup,_=stage(g,-1.001*force,pr)
                    end,ts,_=stage(up,zero,pr)
                    assert len(tlo)==0 and tup[0]==hit and len(tup)==len(set(tup))==2*n
                    assert not ts and np.array_equal(end,minus)
                    rows.append(dict(kind=kind,L=L,n=n,rep=rep,order=pr,site0=hit,pstar=p0,
                        below=len(tlo),above=len(tup),after=len(ts),moved=int((end^plus).sum()),
                        eig_error=err,first_minus_at=tup.index(next(x for x in tup if x>=n))+1))
    save('paired_checks',rows)
    print('full traces',len(rows),'max spectral abs error',max(r['eig_error'] for r in rows))
def ensemble():
    rows=[];R=4096
    for kind in ['cycle','torus','tree']:
        for L in [4,6,8,12,16,24,32]:
            n=L*L;k,Lap,G=substrate(kind,L)
            beta=c*G.diagonal();fix=c*G[:,0];site=np.arange(n)
            for nu in [.5,1.,2.]:
                rng=np.random.default_rng(52418+n*10+int(2*nu))
                scale=width/np.sum(beta**nu)**(1/nu)
                def hit(coeff,p):return -np.expm1(np.log1p(-np.minimum((p*coeff/width)**nu,1-1.e-15)).sum())
                opt=[];other=[]
                for _ in range(R//256):
                    U=width*rng.random((256,n))**(1/nu)
                    opt.extend((U/beta).min(1))
                    # Remote sites on the cycle can have subnormal influence.
                    # Such unrepresentably large ratios contribute +inf to the minimum.
                    with np.errstate(over='ignore'):
                        costs=np.divide(U,fix,out=np.full_like(U,np.inf),where=fix>0)
                    other.extend(costs.min(1))
                opt=np.array(opt);other=np.array(other)
                assert np.all(opt<=other+1.e-15)
                lo,med,hi=np.quantile(opt,[.1,.5,.9])
                rows.append(dict(kind=kind,n=n,L=L,nu=nu,replicates=R,scale=scale,lo=lo,median=med,hi=hi,
                    median_site0=np.median(other),opt_prob=hit(beta,scale),site0_prob=hit(fix,scale),
                    opt_observed=(opt<scale).mean(),site0_observed=(other<scale).mean(),
                    normalized_median=med/scale,expected_limit=np.log(2)**(1/nu)))
    save('paired_scaling',rows)
    print('scaling study',len(rows),'cells',R,'samples per cell')
    for r in rows:
        if r['nu']==1 and r['L'] in [4,32]:print(r)
if __name__=='__main__':fullcheck();ensemble()

