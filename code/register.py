"""Reachability checks for the planar k-arm register.

From the project root run python code/register.py. The integer state is a
bit mask of exchanged arms. Bit i selects the arm at angle 360*i/k degrees.
Each row starts at the exact (up to roundoff) unloaded graph equilibrium.
Permanent springs are represented by active edges with unreachable cutoffs.
"""
import csv
from pathlib import Path
from flow import Pulse, net
import numpy as np

def parameters(k,m):
    amp = .01/m
    a = 1-np.cos(np.pi/k)
    w = amp*a/(16*k)
    delta = w*amp*(1-a/2)
    T = 1
    while (1+T)*np.exp(-T) >= a/8:
        T += 1
    return amp,w,delta,T

def build(k,m):
    _,w,delta,_ = parameters(k,m)
    roots = 1+(2*m+1)*np.arange(k)
    n = 1+k*(2*m+1)
    A = np.zeros((n,2))
    for i,r in enumerate(roots):
        A[r+1:r+2*m+1] = (16/15+delta+np.arange(2*m)[:,None])*net.direction(360*i/k)
    K = np.ones(n)
    K[roots] -= w
    e = (roots[:,None]+np.arange(2*m)).ravel()
    old = np.tile(np.arange(2*m)%2==1,k)
    i = np.r_[np.zeros(k,dtype=int),e]
    j = np.r_[roots,e+1]
    stiffness = np.r_[np.full(k,w),np.ones(len(e))]
    on = np.r_[np.zeros(k),np.where(old,.30,1.40)]
    # Convexity bounds every node norm by 2*m+1 at all times.
    off = np.r_[np.full(k,4*m+3),np.where(old,.45,1.50)]
    g0 = np.r_[np.ones(k,dtype=bool),old]
    return net.Network(A,0,i,j,K,stiffness,on,off,np.eye(n)[i]-np.eye(n)[j],g0)

def mask(p,k,m,bits):
    g = p.g0.copy()
    for i in range(k):
        if bits & (1<<i):
            g[k+2*m*i:k+2*m*(i+1)] ^= True
    return g

def trials(k,m,h=.025):
    p = build(k,m)
    amp,w,delta,T = parameters(k,m)
    rests = [net.equilibrium(p,mask(p,k,m,b)) for b in range(1<<k)]
    assert min(np.min(x.margin) for x in rests)>0
    for b,r in enumerate(rests):
        for i in range(k):
            angle = 360*i/k
            target = b | (1<<i)
            goal = rests[target]
            start = k+2*m*i
            order = [] if b==target else list(range(start,start+2*m))
            final,loaded,up,down = net.pulse(p,r,angle,amp)
            assert [e.edge for e in up+down] == order
            assert all(e.eligible==1 for e in up+down)
            assert np.array_equal(final.g,goal.g)
            assert np.max(abs(final.X-goal.X))<1.e-12
            s = Pulse(p,r,angle,amp,T=T,h=h,tail=28+4*m)
            assert [e.edge for e in s.events] == order
            assert np.array_equal(s.g,goal.g)
            assert np.max(abs(s.final.X-goal.X))<1.e-12
            assert np.all(final.g[:k]) and np.all(s.g[:k])
            times = [e.end for e in s.events]
            yield dict(k=k,m=m,n=len(p.A),p=amp,w=w,delta=delta,T=T,h=h,
                       start_mask=b,ray=i,angle=angle,final_mask=target,
                       step_load=len(up),step_release=len(down),flow_load=len(s.load)-1,
                       flow_release=len(s.after)-1,flow_D=s.D,
                       first=times[0] if times else None,last=times[-1] if times else None,
                       energy_error=s.error,rest_min_margin=min(r.margin[k:]),
                       flow_times=' '.join(f'{t:.12g}' for t in times))

def main():
    dest = Path(__file__).resolve().parents[1]/'data'/'register.csv'
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w',newline='') as f:
        writer = None
        for k in (3,4):
            for m in (2,4):
                rows = list(trials(k,m))
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                hits = [d for d in rows if d['flow_D']]
                print('k,m,T',k,m,rows[0]['T'],'changes',len(hits),'of',len(rows),
                      'pre-release counts',sorted({d['flow_load'] for d in hits}),
                      'step release counts',sorted({d['step_release'] for d in hits}),
                      'last-time range',min(d['last'] for d in hits),max(d['last'] for d in hits),
                      'min margin',min(d['rest_min_margin'] for d in rows),
                      'max energy error',max(d['energy_error'] for d in rows),flush=True)
if __name__=='__main__':
    main()
