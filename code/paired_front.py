"""A continuously monitored single-pulse experiment in the two-partner model.

Run with Python 3, NumPy and SciPy. Time, force and position are dimensionless.
Outputs are written to ./paired_front_data. No equilibrium update rule or
preassigned order of the two types of events is used during the trajectory.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, minimize_scalar

N=59
SITE=N//2                      # zero-based
AMP=0.003
HOLD=1.05
T_END=32.
SEED=621
a=4/11

def system():
    D=np.diff(np.eye(N),axis=0)
    L=.5*D.T@D
    U=np.random.default_rng(SEED).uniform(.00080,.00099,N)
    U[SITE]=.00073
    I=np.eye(N); Z=np.zeros_like(I)
    H0=np.block([[I+L,Z,Z],[Z,1.5*I,-.5*I],[Z,-.5*I,1.5*I]])
    # The oriented distances in this trajectory are positive. Checked at all times.
    B=np.block([[-I,I,Z],[I,Z,-I]])
    on=np.repeat([.25,1.1],N)
    off=np.r_[a+U,np.full(N,1.3)]
    J=(on**2+off**2)/4; h=(off**2-on**2)/4
    return L,U,H0,B,on,off,J,h

L,U,H0,B,on,off,J,h=system()
plus=np.arange(2*N)<N
X0=np.repeat([4/11,8/11,-12/11],N)
X1=np.repeat([-4/11,12/11,-8/11],N)
RHS=np.repeat([0.,2.,-2.],N)
def stiffness(g):return H0+B[g].T@B[g]
def energy(y,g,amp):
    return .5*y@stiffness(g)@y-RHS@y+amp*y[SITE]-J[g].sum()
def static_check():
    G=np.linalg.inv(11/7*np.eye(N)+L)
    r=U/(4/7*G[:,SITE]); j=r.argmin()
    assert j==SITE and r[j]>AMP
    e,V=eigh(stiffness(plus))
    q=-(B[SITE]@V)*V[SITE]/e
    gain=lambda t:q@(1.-np.exp(-e*t))
    result=minimize_scalar(lambda t:-gain(t),bounds=(0,5),method='bounded')
    assert abs(gain(100)-4/7*G[SITE,SITE])<1e-13
    return dict(static_threshold=r[j],static_gain=gain(100),peak_time=result.x,
                peak_gain=gain(result.x),source_U=U[SITE],gain_at_095=gain(.95))
class Branch:
    """Analytic flow and first exit search from a fixed graph."""
    def __init__(self,t,y,g,amp):
        self.start=t;self.g=g.copy();self.amp=amp
        self.e,V=eigh(stiffness(g))
        self.xeq=V@((V.T@RHS-amp*V[SITE])/self.e)
        self.vec=V*(V.T@(y-self.xeq))
        # A positive score is a violation. Extra rows detect sign reversals.
        m=B@self.vec; gap=B@self.xeq; s=np.where(g,1.,-1.)
        self.base=np.r_[s*(gap-np.where(g,off,on)),-gap]
        self.C=np.vstack((s[:,None]*m,-m))
        self.D=-self.C*self.e
        self.D2=np.abs(self.D)*self.e
        assert np.max(self.score(0))<0
    def eval(self,dt):
        return self.xeq+self.vec@np.exp(-self.e*dt)
    def score(self,dt):
        return self.base+self.C@np.exp(-self.e*dt)
    def first(self,stop):
        def search(l,r,F,G):
            # Linear interpolation error <= (r-l)^2 sup|f''|/8 for each score.
            v=np.exp(-self.e*l)
            bound=self.D2@v
            possible=np.maximum(F,G)+bound*((r-l)**2/8)>=-5e-14
            if not possible.any():return None
            if np.all((self.D@v-bound*(r-l))[possible]>0):
                hits=np.flatnonzero(G>=0)
                if not len(hits):return None
                roots=[(brentq(lambda s:self.score(s)[j],l,r,xtol=1.e-14),j) for j in hits]
                return min(roots)
            assert r-l>1.e-11, 'near-tangency or degenerate contact'
            mid=.5*(l+r)
            M=self.score(mid)
            return search(l,mid,F,M) or search(mid,r,M,G)
        return search(0.,stop,self.score(0.),self.score(stop))

def run(hold=HOLD,amp=AMP):
    y=X0.copy();g=plus.copy();t=0.
    events=[];branches=[]
    for stop,p in [(hold,amp),(T_END,0.)]:
        while t<stop:
            q=Branch(t,y,g,p)
            branches.append(q)
            root=q.first(stop-t)
            tau,j=root if root else (stop-t,None)
            new=q.eval(tau)
            diss=energy(y,g,p)-energy(new,g,p)
            assert diss>=-2.e-12
            t=t+tau if root else stop
            y=new
            if root is None:break
            assert j<2*N, 'unexpected change in sign of an oriented gap'
            score=q.score(tau)
            assert abs(score[j])<1.e-12
            assert np.delete(score,j).max()<-1.e-12
            derivative=q.D[j]@np.exp(-q.e*tau)
            assert derivative>0
            gb=g.copy();gb[j]=~gb[j]
            assert abs(energy(y,g,p)-energy(y,gb,p)-h[j])<1.e-11
            events.append(dict(time=t,site0=j%N,distance=abs(j%N-SITE),edge='plus' if j<N else 'minus',
                            event='break' if g[j] else 'form',load=p,gap=B[j]@y,crossing_speed=derivative,
                            x=y[j%N],zp=y[N+j%N],zm=y[2*N+j%N],old=int(gb[:N].sum()),new=int(gb[N:].sum())))
            g=gb
            assert len(events)<5*N
    # Nonnegative stiffness gap >= 1 and edge operator norm sqrt(2) control
    # any remaining future excursion around the final equilibrium.
    assert branches[-1].base.max()+np.sqrt(2)*np.linalg.norm(y-branches[-1].xeq)<0
    assert np.max(abs(y-branches[-1].xeq))<1.e-10
    return events,branches
def sample(branches,t):
    q=branches[np.searchsorted([b.start for b in branches],t,side='right')-1]
    return q.eval(t-q.start),q.g.copy(),q.amp

def save(path,rows):
    with open(path,'w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def main():
    out=Path('paired_front_data');out.mkdir(exist_ok=True)
    details=static_check()
    print(details)
    ev,b=run()
    print('Count, first, last',len(ev),ev[0],ev[-1])
    print('Minimum separation',np.diff([e['time'] for e in ev]).min())
    print('First formation',next(e for e in ev if e['event']=='form'))
    print('Last break',next(e for e in reversed(ev) if e['event']=='break'))
    print('Release',sum(e['time']<HOLD for e in ev))
    assert len(ev)==2*N
    assert np.array_equal(b[-1].g,~plus)
    assert np.max(abs(b[-1].xeq-X1))<1.e-12
    assert len(run(.95)[0])==0
    save(out/'events.csv',ev)
    save(out/'input.csv',[dict(site0=i,U=u) for i,u in enumerate(U)])
    save(out/'controls.csv',[details])
    sampled=[]
    for t in np.arange(0.,T_END+.005,.01):
        y,g,p=sample(b,t)
        row=dict(time=t,load=p,old=int(g[:N].sum()),new=int(g[N:].sum()),energy=energy(y,g,p))
        row.update({f'{name}_{i}':v for name,x in zip(['x','zp','zm'],np.split(y,3)) for i,v in enumerate(x)})
        sampled.append(row)
    save(out/'trajectory.csv',sampled)
if __name__=='__main__':main()
