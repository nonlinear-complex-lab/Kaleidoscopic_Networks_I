"""All-state tests for rewriting with a single actuator.

Run python code/rewrite.py. Pulse amplitudes change the model parameters,
so each amplitude identifies a separate network. Masks use bit i for edge i.
Both procedures begin at the full unloaded equilibrium for the given mask.
Event brackets use a spacing of .025 and post-release tails of 28 time units.
"""
from pathlib import Path
import csv
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from flow import Pulse, net
import numpy as np

DATA = Path(__file__).resolve().parents[1]/'data'
AMPLITUDES = (.1,.01,.001)

def simulate(model,rest,goal,angle,amp,T,index,h=.025):
    """Check all events, their directions and final relaxed positions."""
    expected = [index] if rest.g[index]!=goal.g[index] else []
    post,loaded,up,down = net.pulse(model,rest,angle,amp)
    assert not down and [q.edge for q in up]==expected
    assert all(q.eligible==1 and q.added==goal.g[q.edge] for q in up)
    assert np.min(loaded.margin)>0 and np.min(post.margin)>0
    s = Pulse(model,rest,angle,amp,T=T,h=h,tail=28.)
    assert [a.edge for a in s.events]==expected
    assert all(a.end<T and a.g[a.edge]!=goal.g[a.edge] for a in s.events)
    assert s.D==len(expected)
    for state in (s.final,post):
        assert np.array_equal(state.g,goal.g)
        assert np.max(np.abs(state.X-goal.X))<1.e-12
    return dict(step_load=len(up),step_release=len(down),flow_load=len(s.load)-1,
                flow_release=len(s.after)-1,flow_time=s.events[0].end if expected else None,
                flow_work=s.W,flow_dissipation=s.Q,flow_jump=s.J,energy_error=s.error)

def pair():
    # Embed the scalar example on the horizontal axis.
    for amp in AMPLITUDES:
        w = .4*amp
        r_on,r_off = 1-.5*amp,1-.1*amp
        model = net.Network(np.array([[0.,0.],[1.,0.]]),0,np.array([0]),np.array([1]),
                            np.ones(2),np.array([w]),np.array([r_on]),np.array([r_off]),
                            np.array([[1.,-1.]]),np.array([False]))
        states = [net.equilibrium(model,np.array([b],dtype=bool)) for b in (0,1)]
        assert all(state.margin.min()>0 for state in states)
        jump = w*(r_off**2-r_on**2)/4
        assert abs(jump-.08*amp**2*(1-.3*amp))<1.e-16
        for b,rest in enumerate(states):
            for sign in (1,-1):
                goal = int(sign>0)
                result = simulate(model,rest,states[goal],0 if sign>0 else 180,amp,2,0)
                exact,err = None,None
                if b!=goal:
                    exact = np.log(2) if goal else -np.log(.3+.08*amp)/(1+.8*amp)
                    err = abs(result['flow_time']-exact)
                    assert err<1.e-10
                yield dict(p=amp,spring=w,r_on=r_on,r_off=r_off,T=2,initial=b,
                           sign=sign,target=goal,cost=jump,ratio=amp/np.sqrt(jump),
                           exact_time=exact,time_error=err,**result)

def write_table(name,rows):
    DATA.mkdir(exist_ok=True)
    with (DATA/(name+'.csv')).open('w',newline='') as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)

def register(k,amp):
    """Vertices are actuator, k roots, k private partners in this order."""
    a = 1-np.cos(np.pi/(2*k))
    b = 1-a/2
    w = a/(32*k)
    d = w*amp
    T = 9
    assert (1+T)*np.exp(-T)<a/8
    n = 2*k+1
    roots = np.arange(1,k+1)
    z = roots+k
    A = np.zeros((n,2))
    A[z] = np.array([net.direction(180*i/k) for i in range(k)])
    K = np.ones(n)
    K[roots] -= w
    i = np.r_[roots,np.zeros(k,dtype=int)]
    j = np.r_[z,roots]
    stiffness = np.repeat([d/2,w],k)
    # The unit ball is invariant. A cutoff at 3 keeps hub springs permanent.
    on = np.repeat([1-b*d,0.],k)
    off = np.repeat([(1+b*d)/(1+d),3.],k)
    g0 = np.repeat([False,True],k)
    model = net.Network(A,0,i,j,K,stiffness,on,off,np.eye(n)[i]-np.eye(n)[j],g0)
    states = []
    for bits in range(1<<k):
        g = g0.copy()
        g[:k] = (bits >> np.arange(k)) & 1
        state = net.equilibrium(model,g)
        assert np.min(state.margin)>0
        states.append(state)
    return model,states,a,w,d,T

def signed_trials(k,amp,h=.025):
    model,states,a,w,d,T = register(k,amp)
    for b,rest in enumerate(states):
        for i in range(k):
            for sign in (1,-1):
                goal = b | (1<<i) if sign>0 else b & ~(1<<i)
                angle = 180*i/k+(180 if sign<0 else 0)
                result = simulate(model,rest,states[goal],angle,amp,T,i,h)
                yield dict(k=k,p=amp,T=T,w=w,d=d,start=b,index=i,sign=sign,
                           angle=angle,target=goal,**result)

def sweep():
    for k in range(2,7):
        for amp in (1.,*AMPLITUDES):
            rows = list(signed_trials(k,amp))
            hits = [r for r in rows if r['flow_load']]
            assert len(hits)==k*(1<<k)==len(rows)//2
            print('k,p',k,amp,'changes',len(hits),'of',len(rows),'time range',
                  min(x['flow_time'] for x in hits),max(x['flow_time'] for x in hits),
                  'max energy error',max(x['energy_error'] for x in rows),flush=True)
            yield from rows

def main():
    rows = list(pair())
    write_table('rewrite_pair',rows)
    print('Pairs, all-state tests',len(rows),'max time error',
          max(x['time_error'] or 0 for x in rows),flush=True)
    write_table('rewrite',sweep())

if __name__=='__main__':
    main()
