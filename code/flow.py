"""Continuous, overdamped motion with event detection on the spectral solution.
A positive crossing of z_e= (2 A_e -1)(|d|^2 - r_e^2) triggers a switch.
The release time is exact. Selected cases have isolated transverse crossings.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
import adaptive_network as net

def start(seed=566,nx=6,ny=5):
    p=net.build(seed,nx,ny)
    state,_=net.relax(p,p.g0)
    return p,state
def U(p,g,x):
    return float((p.K[:,None]*(x-p.A)**2).sum()/2+g@(p.k*(.5*((p.inc@x)**2).sum(1)-.25*(p.on**2+p.off**2))))
def vel(p,g,x,f):
    v=p.K[:,None]*(p.A-x)-p.inc.T@((p.k*g)[:,None]*(p.inc@x))
    v[p.ind]+=f
    return v
@dataclass
class Piece:
    t:float
    end:float
    g:np.ndarray
    f:np.ndarray
    xs:np.ndarray
    E:np.ndarray
    V:np.ndarray
    z:np.ndarray
    edge:int
    def at(self,absolute):
        a=np.asarray(absolute)
        u=np.exp(-(a[...,None]-self.t)*self.E)[...,None]*self.z
        return self.xs+self.V@u
    def v(self,absolute):
        a=np.asarray(absolute)
        return self.V@((-self.E*np.exp(-(a[...,None]-self.t)*self.E))[...,None]*self.z)
    def diss(self):
        return .5*np.dot(self.E*(-np.expm1(-2*(self.end-self.t)*self.E)),(self.z**2).sum(1))

def stage(p,g,x,f,t,end,h=.025,frozen=False):
    out=[]
    while end-t>1.e-12:
        A=net.stiffness(p,g)
        lam,v=np.linalg.eigh(A)
        rhs=p.K[:,None]*p.A
        rhs[p.ind]+=f
        xs=np.linalg.solve(A,rhs)
        z=v.T@(x-xs)
        dt=end-t
        hit=-1
        if not frozen:
            # Sampling is only for brackets. All positions are given by the matrix exponential.
            ts=np.arange(h,dt,h)
            if len(ts) and abs(ts[-1]-dt)<1e-11: ts=ts[:-1]
            ts=np.r_[ts,dt]
            rad=np.where(g,p.off,p.on)
            sign=2.*g-1
            d0=p.inc@xs
            b=p.inc@v
            dev0=sign*(((p.inc@x)**2).sum(1)-rad**2)
            assert dev0.max()<1e-9
            # Tail enclosure from the decay of ||X-X*||.
            margin=np.min(-sign*(np.linalg.norm(d0,axis=1)-rad))
            if margin>0:
                r=np.sqrt(2.)*np.linalg.norm(z)
                if r<margin:ts=np.empty(0)
                else:ts=ts[:np.searchsorted(ts,np.log(r/margin)/lam[0])+1]
            states=np.exp(-ts[:,None]*lam)
            m0=states@(z[:,0,None]*b.T)+d0[:,0]
            m1=states@(z[:,1,None]*b.T)+d0[:,1]
            d2=m0*m0+m1*m1
            for axis in range(2,x.shape[1]):
                d2+=(states@(z[:,axis,None]*b.T)+d0[:,axis])**2
            allz=sign*(d2-rad**2)
            pos=np.flatnonzero((allz>0).any(axis=1))
            if len(pos):
                a=pos[0]
                t0=0. if a==0 else ts[a-1]
                t1=ts[a]
                roots=[]
                for e in np.flatnonzero(allz[a]>0):
                    def measure(s):
                        d=d0[e]+(b[e]*np.exp(-lam*s))@z
                        return sign[e]*(d@d-rad[e]**2)
                    roots.append((brentq(measure,t0,t1,xtol=1e-13),int(e)))
                dt,hit=min(roots)
                if len(roots)>1:assert np.partition([r[0] for r in roots],1)[1]-dt>1e-10
        seg=Piece(t,t+dt,g,f,xs,lam,v,z,hit)
        out.append(seg)
        x=seg.at(seg.end)
        t=seg.end
        if hit>=0:
            g=g.copy()
            g[hit]=~g[hit]
        assert len(out)<500
    return out,g,x

class Pulse:
    def __init__(self,p,rest,angle,amp=.9,T=2.,h=.025,tail=28.,frozen=False):
        self.p,self.rest,self.angle,self.amp,self.T=p,rest,angle,amp,T
        self.f=amp*net.direction(angle)
        self.end=T+tail
        self.load,g,x=stage(p,rest.g,rest.X,self.f,0.,T,h,frozen)
        self.XT=x
        self.after,g,x=stage(p,g,x,np.zeros(2),T,self.end,h,frozen)
        self.parts=self.load+self.after
        self.idx=np.array([a.t for a in self.parts])
        self.events=[a for a in self.parts if a.edge>=0]
        self.final=net.equilibrium(p,g)
        self.g=g
        self.D=int((g^rest.g).sum())
        self.W=float(self.f@(self.XT[p.ind]-rest.X[p.ind]))
        self.Q=sum(a.diss() for a in self.parts)
        self.J=sum(p.k[a.edge]*(p.off[a.edge]**2-p.on[a.edge]**2)/4 for a in self.events)
        self.error=abs(U(p,g,x)-U(p,rest.g,rest.X)+self.Q+self.J-self.W)
        assert self.error<1e-9
        if not frozen:
            assert self.final.margin.min()>0
            slack=np.min((2*g-1)*(np.where(g,p.off,p.on)-np.linalg.norm(p.inc@self.final.X,axis=1)))
            assert np.sqrt(2.)*np.linalg.norm(x-self.final.X)<slack
    def segment(self,t):return self.parts[max(0,int(np.searchsorted(self.idx,t,side='right'))-1)]
    def at(self,t):
        a=self.segment(t)
        return a.at(t),a.g,a.v(t)
    def describe(self):
        return ' '.join(('%+.4f'%a.end)+(' -' if a.g[a.edge] else ' +')+self.p.label(a.edge) for a in self.events)
    def measures(self):
        p=self.p
        return [len(self.load)-1,len(self.after)-1,self.D,int(self.g.sum()), max(net.components(p,self.g)),float(np.linalg.norm(self.rest.X-self.final.X)),sum(1 for a in self.events if a.g[a.edge])]
if __name__=='__main__':
    p,r=start()
    for t in [.5,1,2,4]:
        print('T',t,'graph',r.g.sum(),net.components(p,r.g))
        for a in range(0,360,15):
            s=Pulse(p,r,a,T=t)
            if s.D or a==0: print(a,s.measures(),s.describe())
