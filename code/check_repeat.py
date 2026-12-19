"""Optional no-missed-exit audit for repeat.py using interval-wise curvature bounds.

Run after repeat.py. All calculations use ordinary double precision.
These are a posteriori numerical checks and do not certify rounding errors.
"""
import os,csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from flow import start,Pulse,net
OUT=Path(__file__).resolve().parents[1]/'data'
p,_=start(566)
TOL=1.e-11
def branch(q):
    """No threshold apart from the reported final crossing on this branch."""
    lam=q.E; b=p.inc@q.V; eq=p.inc@q.xs; s=2.*q.g-1
    r2=np.where(q.g,p.off,p.on)**2
    # d_e(t)=d_e^* + sum_j c_ej exp(-lambda_j t) for t measured from q.t.
    # The jth coefficient is b_ej*z_j, a vector in the plane.
    abs_c=np.abs(b)*np.linalg.norm(q.z,axis=1)[None,:]
    e_norm=np.linalg.norm(eq,axis=1)
    def score(v):
        d=eq+b@(v[:,None]*q.z)
        return s*((d*d).sum(axis=1)-r2)
    end=q.end-q.t
    va=np.ones_like(lam);vend=np.exp(-lam*end)
    at_start=score(va);at_end=score(vend)
    assert np.max(at_start)<-TOL
    last=q.edge
    rate=np.inf;res=0.
    if last>=0:
        gap=eq[last]+(b[last]*vend)@q.z
        slope=-(b[last]*vend*lam)@q.z
        rate=float(2*s[last]*(gap@slope));res=abs(at_end[last])
        assert rate>TOL and res<TOL
        slack=-np.max(np.delete(at_end,last))
    else:slack=-at_end.max()
    assert slack>TOL
    # A twice differentiable scalar function on an interval of length w differs
    # from its chord by at most (w^2/8)*sup |f''|. The endpoint of an interval
    # ending in an exit is tested instead using a strict derivative lower bound.
    stack=[(0.,end,va,at_start,at_end,last,0)]
    leaves=0;maxdepth=0
    while stack:
        left,right,vlo,flo,fhi,hit,depth=stack.pop()
        width=right-left
        # Upper bounds for norm of displacement, velocity and acceleration.
        A0=e_norm+abs_c@vlo; vl=vlo*lam
        A1=abs_c@vl; A2=abs_c@(vl*lam)
        curv=2*(A1*A1+A0*A2)
        upper=np.maximum(flo,fhi)+curv*(width*width/8)
        allowed=True
        if hit>=0:
            allowed=rate>curv[hit]*width+TOL
            upper[hit]=-np.inf
        if allowed and upper.max() < -TOL:
            leaves+=1;maxdepth=max(maxdepth,depth)
            continue
        assert depth<52,'Unresolved grazing event or incorrect branch'
        mid=(left+right)/2
        vm=np.exp(-lam*mid);fm=score(vm)
        assert fm.max()<0., 'Unreported strict violation'
        stack.append((mid,right,vm,fm,fhi,hit,depth+1))
        stack.append((left,mid,vlo,flo,fm,-1,depth+1))
    return leaves,maxdepth,rate,res,slack

def solve(job):
    amp,m,k,gm,actions=job
    g=np.unpackbits(np.frombuffer(bytes.fromhex(gm),dtype=np.uint8))[:len(p.i)].astype(bool)
    rest=net.equilibrium(p,g)
    n=0;maxdepth=0;ev=0;segments=0;minrate=np.inf;maxerr=0.;minslack=np.inf
    for ang,mask,S,S_release in actions:
        u=Pulse(p,rest,ang,amp=amp,T=4.,h=.0125)
        assert np.packbits(u.g).tobytes().hex()==mask
        assert len(u.events)==S and len(u.after)-1==S_release
        ev+=S
        for q in u.parts:
            segments+=1
            leaves,dep,slope,err,slack=branch(q)
            n+=leaves;maxdepth=max(maxdepth,dep);minrate=min(minrate,slope)
            maxerr=max(maxerr,err);minslack=min(minslack,slack)
    return dict(amp=amp,menu=m,state=k,first_angle=actions[0][0],directions=len(actions),
                segments=segments,events=ev,intervals=n,max_depth=maxdepth,
                min_event_slope=minrate,max_event_residual=maxerr,min_other_end_slack=minslack)

def jobs():
    with (OUT/'repeat_states.csv').open() as f:
        masks={(float(r['amp']),int(r['menu']),int(r['state'])):r['mask'] for r in csv.DictReader(f)}
    actions=defaultdict(list)
    with (OUT/'repeat_actions.csv').open() as f:
        for r in csv.DictReader(f):
            a,m,k,j=float(r['amp']),int(r['menu']),int(r['source']),int(r['target'])
            actions[a,m,k].append((float(r['angle']),masks[a,m,j],int(r['S']),int(r['S_release'])))
    for key,rows in actions.items():
        assert len(rows)==key[1]
        for i in range(0,len(rows),24):
            yield (*key,masks[key],rows[i:i+24])
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.environ.get('KN_WORKERS','4'))) as pool:
        results=list(pool.map(solve,jobs()))
    with (OUT/'repeat_check.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=results[0].keys());wr.writeheader();wr.writerows(results)
    for key in ('directions','segments','events','intervals','max_depth','min_event_slope','max_event_residual','min_other_end_slack'):
        fn=max if key.startswith('max') else min if key.startswith('min') else sum
        print(key,fn(r[key] for r in results))
