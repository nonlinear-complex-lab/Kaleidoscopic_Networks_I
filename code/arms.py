"""Verify the four-arm construction for the step and continuous protocols.

Run python code/arms.py from the project root. All angular quantities in
the CSV are degrees. Add --audit to repeat the sweep at half the time
mesh and test follow-up pulses at the four exchanged equilibria.
Edges are zero-based in arm order +x,-x,+y,-y.
"""
from pathlib import Path
import argparse
import csv
from flow import Pulse, net
import numpy as np

AXES = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
T = 3.

def build(m):
    eps = .01/m
    j = np.arange(1,8*m+1)
    i = j-1
    i[::2*m] = 0
    s = (j-1)%(2*m)
    old = s%2 == 1
    A = np.vstack([np.zeros(2), AXES[(j-1)//(2*m)]*(16/15+eps+s[:,None])])
    return net.Network(A,0,i,j,np.ones(len(A)),np.ones(len(j)),
                       np.where(old,.30,1.4),np.where(old,.45,1.5),
                       np.eye(len(A))[i]-np.eye(len(A))[j],old)

def check(m, h=.025):
    p = build(m)
    r = net.equilibrium(p,p.g0)
    eps = .01/m
    amp = 1.2*eps
    L = 1.4+eps
    assert min(r.margin)>0
    assert np.isclose(net.stability_radius(p,r),eps,rtol=1e-11,atol=1e-13)
    q = amp*np.array([1.,-np.expm1(-T)])
    thresholds = (eps*(2.8+eps)+q*q)/(2*L*q)
    angles = np.rad2deg(np.arccos(thresholds))
    rays = sorted([*range(0,360,15),*((a+b*c+d)%360 for a in range(0,360,90)
                   for b in (-1,1) for c in angles for d in (-.01,.01))])
    print('m',m,'step, flow half-angles',angles,flush=True)
    for angle in rays:
        z = AXES@net.direction(angle)
        a = int(np.argmax(z))
        expect = list(range(2*m*a,2*m*(a+1)))
        step, _, up, down = net.pulse(p,r,angle,amp)
        assert [e.edge for e in up] == (expect if z[a]>thresholds[0] else [])
        assert not down and all(e.eligible==1 for e in up) and min(step.margin)>0
        s = Pulse(p,r,angle,amp,T=T,h=h,tail=28+4*m)
        assert [e.edge for e in s.events] == (expect if z[a]>thresholds[1] else [])
        assert s.D == len(s.events)
        assert not s.D or np.array_equal(s.g,step.g)
        times = [e.end for e in s.events]
        first_err = None
        if times:
            u = L*z[a]
            d = eps*(2.8+eps)/(u+np.sqrt(u*u-eps*(2.8+eps)))
            first_err = abs(times[0]+np.log1p(-d/amp))
            assert first_err < 1e-9
        yield dict(m=m, n=8*m+1, epsilon=eps, amplitude=amp, duration=T,
                   angle=angle, step_half_angle=angles[0], flow_half_angle=angles[1],
                   step_arm=a if up else -1, flow_arm=a if times else -1,
                   step_load=len(up), step_release=len(down), flow_load=len(s.load)-1,
                   flow_release=len(s.after)-1, flow_D=s.D, flow_first=times[0] if times else None,
                   flow_last=times[-1] if times else None, flow_first_error=first_err,
                   flow_balance_error=s.error, h=h, tail=28+4*m,
                   flow_times=' '.join(f'{t:.12g}' for t in times))

def audit(m, rows):
    err = 0.
    for x,y in zip(rows,check(m,h=.0125),strict=True):
        for k in ('angle','flow_D','flow_arm','flow_release','flow_load'):
            assert x[k] == y[k]
        if y['flow_D']:
            err = max(err,abs(x['flow_last']-y['flow_last']),
                      abs(x['flow_first']-y['flow_first']))
    assert err < 1e-9
    p = build(m)
    amp = .012/m
    for arm in range(4):
        g = p.g0.copy()
        g[arm*2*m:(arm+1)*2*m] ^= True
        rest = net.equilibrium(p,g)
        slack = (2*g-1)*(np.where(g,p.off,p.on)-np.linalg.norm(p.inc@rest.X,axis=1))
        assert min(slack)>.04
        for angle in range(0,360,15):
            _, _, up, down = net.pulse(p,rest,angle,amp)
            assert not up and not down
            s = Pulse(p,rest,angle,amp,T=T,h=.025,tail=28+4*m)
            assert not s.events
    print('Max shift in first/last time',err,'post-exchange null tests per protocol',4*24)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1]/'data'/'arms.csv'
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w',newline='') as f:
        writer = None
        for m in (1,2,4,8,16):
            rows = list(check(m))
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            hits = [d for d in rows if d['flow_D']]
            print('step hits',sum(d['step_load']>0 for d in rows),'flow hits',len(hits),
                  'of',len(rows),'load counts',sorted({d['flow_load'] for d in hits}),
                  't_last range',min(d['flow_last'] for d in hits),max(d['flow_last'] for d in hits),
                  'max first error',max(d['flow_first_error'] for d in hits),
                  'max energy error',max(d['flow_balance_error'] for d in rows),flush=True)
            if args.audit:
                audit(m,rows)
if __name__=='__main__':
    main()
