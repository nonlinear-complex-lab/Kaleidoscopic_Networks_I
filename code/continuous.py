"""Continuously monitored negative steps and two pulse controls.

Run with Python 3 and NumPy. A permanent scalar backbone has weighted
Laplacian L. Unit mobility, unit diagonal anchors, unit switchable spokes.
The prepared all-bound state is (x,z)=(1/3,2/3). Gain h_ii relates a
negative unit step on x_i to the excess of z_i-x_i over 1/3, before
any switch. The response ratios in the table compare the two thresholds
for *targeting the specified spoke*. A random or optimized first break
over many heterogeneous spokes is a separate statistic.

The spectral expressions are exact in real arithmetic. Table entries and
cross-checks use floating point. No time stepping, numerical differentiation
or finite time cutoff is used to locate a maximum.
"""
from pathlib import Path
import csv
import math
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'data'


def store(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def modes(geometry,size,site):
    """Laplacian eigenvalues and diagonal projector weights before aggregation."""
    k=np.arange(size)
    if geometry=='path':
        # DCT-II eigenmodes, path with conductance 1/2 and open ends.
        lam=2*np.sin(np.pi*k/(2*size))**2
        weight=2*np.cos(np.pi*(site+.5)*k/size)**2/size
        weight[0]=1/size
    elif geometry=='cycle':
        # Fourier modes, cycle with conductance 1/2.
        lam=2*np.sin(np.pi*k/size)**2
        weight=np.full(size,1/size)
    elif geometry=='torus':
        # Square torus with conductance 1/4, size is side length.
        term=np.sin(np.pi*k/size)**2
        lam=(term[:,None]+term[None,:]).ravel()
        weight=np.full(size*size,1/(size*size))
    else:
        raise ValueError(geometry)
    assert abs(weight.sum()-1)<1e-13
    return lam,weight


def response(geometry,size,site):
    lam,w=modes(geometry,size,site)
    omega=np.hypot(1.,.5*lam)
    fast=2+.5*lam+omega
    slow=2+.5*lam-omega
    # Rationalized value of ((1+lam/2)/omega-1)/2.
    c=lam/(2*omega*(1+.5*lam+omega))
    def scaled_slope(t):
        # Strictly decreasing; limit at infinity is negative infinity.
        return w@((1+c)*np.exp((2-fast)*t)-c*np.exp((2-slow)*t))
    def h(t):
        return w@(-(1+c)*np.expm1(-fast*t)/fast+c*np.expm1(-slow*t)/slow)
    lo,hi=0.,1.
    while scaled_slope(hi)>0:
        hi*=2
    while hi-lo>2.e-14:
        mid=(lo+hi)*.5
        if scaled_slope(mid)>0:
            lo=mid
        else:
            hi=mid
    t=(lo+hi)*.5
    g=w@(1./(1.5+lam))
    static=g*.5
    dynamic=h(t)
    assert abs(w@((1+c)/fast-c/slow)-static)<2.e-14
    assert static<dynamic<g
    assert abs(scaled_slope(t)*np.exp(-2*t))<1.e-13
    return dict(geometry=geometry,size=size,n=len(w),site_zero_based=site,
                position=('end' if site==0 else 'central') if geometry=='path' else 'any',
                Gii=g,static_gain=static,dynamic_peak=dynamic,
                critical_force_ratio=static/dynamic,peak_time=t,
                root_bracket_width=hi-lo,abs_slope=abs(scaled_slope(t)*np.exp(-2*t)))


def check_full(row):
    """Independent full 2n-dimensional symmetric eigensolve for n<=64."""
    n=row['n'];i=row['site_zero_based'];kind=row['geometry']
    A=np.zeros((n,n))
    if kind=='torus':
        side=row['size']
        for j in range(n):
            y,x=divmod(j,side)
            for k in (side*y+(x+1)%side,side*((y+1)%side)+x):
                A[j,k]=A[k,j]=.25
    else:
        for j in range(n-1):
            A[j,j+1]=A[j+1,j]=.5
        if kind=='cycle':
            A[0,-1]=A[-1,0]=.5
    L=np.diag(A.sum(axis=1))-A
    I=np.eye(n)
    H=np.block([[2*I+L,-I],[-I,2*I]])
    vals,Q=np.linalg.eigh(H)
    t=row['peak_time']
    w=(Q[i]-Q[n+i])*Q[i]
    errs=[abs(w@(-np.expm1(-vals*t)/vals)-row['dynamic_peak']),
          abs(w@np.exp(-vals*t)),abs(w@(1/vals)-row['static_gain'])]
    assert max(errs)<1.e-12
    return max(errs)


def controls():
    """Verify two pair examples without discretizing the pre-switch dynamics."""
    # Pair 1. Empty isolated nodes with anchors (0,1), kappa=(1,1), k=2.
    # A continuous step p=2 starts with d=1 and then d=-1+2 exp(-t).
    t_on=-math.log(.7)
    assert abs(-1+2*math.exp(-t_on)-.4)<1e-14
    assert t_on<2 and abs(1-2)>.4 and abs(1-2)/5<.65
    # Occupied step and release give d'=(1-p)-5d, so no further switch.
    rows=[dict(control='skipped_formation',held_time=2,continuous_hit=t_on,
               endpoint_final=0,ramp_final=1,continuous_final=1,
               release_min_gap_bound='',bonded_final_signed_gap=.2)]
    # Pair 2. Anchors (0,1), kappa=(4,1), k=2. Input (-4,-1).
    # In the absence of rupture, both endpoint equilibria have gap 2/7.
    def d(t):
        return 2/7+.6*(math.exp(-2*t)-math.exp(-7*t))
    lo,hi=0.,.2
    assert d(lo)<.5<d(hi) and hi<math.log(7/2)/5
    for _ in range(54):
        t=.5*(lo+hi)
        if d(t)>.5:
            hi=t
        else:
            lo=t
    hit=(lo+hi)*.5
    H=np.array([[6.,-2.],[-2.,3.]])
    start=np.linalg.solve(H,np.array([0.,1.]))
    target=np.linalg.solve(H,np.array([-4.,0.]))
    assert np.allclose(target,start-1)
    vals,Q=np.linalg.eigh(H)
    x,y=target+Q@(np.exp(-vals*hit)*(Q.T@(start-target)))
    assert abs(y-x-.5)<1.e-13 and y>0 and 0<x+1<8/7
    # During the detached hold, d(s)=1+y exp(-s)-(x+1) exp(-4s)>=1-.5exp(-s).
    # From release, d(s)=1+(y2-1)exp(-s)-x2 exp(-4s).
    x2=-1+(x+1)*np.exp(-4*(2-hit))
    y2=y*np.exp(-(2-hit))
    lower=1-3*4**(-4/3)-(x2+1)
    assert y2>0 and lower>.526
    rows.append(dict(control='transient_rupture',held_time=2,continuous_hit=hit,
                     endpoint_final=1,ramp_final=1,continuous_final=0,
                     release_min_gap_bound=lower,bonded_final_signed_gap=2/7))
    return rows


def main():
    rows=[]
    for size in (4,8,16,32,64,128,256,512,1024):
        for kind,site in [('cycle',0),('path',0),('path',size//2),('torus',0)]:
            if kind=='torus' and size>128:
                continue
            row=response(kind,size,site)
            row['full_check_max_abs_error']=check_full(row) if row['n']<=64 else ''
            rows.append(row)
            print(f"{kind:6s} n={row['n']:5d} {row['position']:7s} "
                  f"R={row['dynamic_peak']:.10f} t={row['peak_time']:.10f} "
                  f"p_dyn/p_stat={row['critical_force_ratio']:.10f}")
    store('continuous.csv',rows)
    examples=controls()
    store('continuous_controls.csv',examples)
    print('Full verification rows:',sum(r['n']<=64 for r in rows))
    print('Max full verification error:',max(r['full_check_max_abs_error'] or 0 for r in rows))
    print('Max root bracket width:',max(r['root_bracket_width'] for r in rows))
    print('Controls:',examples)

if __name__=='__main__':
    main()
