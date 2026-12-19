"""Equilibrium switches on nonparallel L2 profiles of increasing rank.
Each row lists coefficients in the orthonormal basis
1, sqrt(2) cos(2 pi s), ..., sqrt(2) cos(2 pi n s)."""
import numpy as np
from paired import save
from scipy.linalg import solve

def simulate(n,rep):
    I=np.eye(n)
    K=I; L=I-.5*(np.roll(I,-1,axis=0)+np.roll(I,1,axis=0))
    eta=.04; c=4/7; M=I+L
    u=np.c_[np.sqrt(1-eta**2)*np.ones(n),eta*I]
    assert np.linalg.matrix_rank(u)==n
    G=solve(M+c*I,I,assume_a='pos')
    xstar=c*G@u
    gap=c*(u-xstar)
    U=np.random.default_rng(86500+100*n+rep).uniform(0,.001,n)
    on=np.r_[np.full(n,.25),np.full(n,1.1)]
    off=np.r_[np.linalg.norm(gap,axis=1)+U,np.full(n,1.3)]
    z=np.zeros_like(I)
    H0=np.block([[M,z,z],[z,1.5*I,-.5*I],[z,-.5*I,1.5*I]])
    B=np.block([[-I,I,z],[-I,z,I]])
    def stage(g,f):
        g=g.copy();count=0
        while True:
            H=H0+B[g].T@B[g]
            x=solve(H,np.r_[f,2*u,-2*u],assume_a='pos')
            d=np.linalg.norm(B@x,axis=1)
            scores=np.where(g,d*d-off*off,on*on-d*d)
            if scores.max()<=0:return g,x[:n],count
            j=scores.argmax()
            g[j]=~g[j];count+=1
            assert count<=3*n and not np.any(g[:n]&g[n:])
    plus=np.arange(2*n)<n
    zero=np.zeros_like(u)
    g,x,S=stage(~plus,zero)
    assert S==0 and np.max(abs(x+xstar))<1e-12
    g,_,S=stage(g,4*M@u)
    assert S==n and not g.any()
    g,_,S=stage(g,M@u)
    assert S==n and np.array_equal(g,plus)
    g,x,S=stage(g,zero)
    err=np.max(abs(x-xstar))
    assert S==0 and err<1.e-12
    rows=[]
    v=np.zeros(n+1);v[0]=.8;v[1]=.6
    A=gap@v
    D=np.linalg.norm(gap,axis=1)
    Z=(2*D*U+U**2)/(np.sqrt(A*A+2*D*U+U**2)+A)
    for name,threshold in [('best',U),('prescribed',Z)]:
        j=np.argmin(threshold/(c*G.diagonal()))
        p=threshold[j]/(c*G[j,j])
        F=zero.copy();F[j]=-p*(gap[j]/D[j] if name=='best' else v)
        _,_,lo=stage(plus,.999*F)
        fin,_,hi=stage(plus,1.001*F)
        last,x,down=stage(fin,zero)
        assert (lo,hi,down)==(0,2*n,0) and np.array_equal(last,~plus)
        rows.append(dict(n=n,replicate=rep,rule=name,site=int(j)+1,pstar=p,
             below=lo,above=hi,release=down,max_error=max(err,np.max(abs(x+xstar)))))
    return rows
if __name__=='__main__':
    rows=[r for n in (8,16,32) for rep in range(8) for r in simulate(n,rep)]
    save('three_axes',rows)
    print('cases',len(rows),'maximum coefficient error',max(r['max_error'] for r in rows))
    rel=[b['pstar']/a['pstar'] for a,b in zip(rows[::2],rows[1::2])]
    print('prescribed / best range',min(rel),max(rel))
