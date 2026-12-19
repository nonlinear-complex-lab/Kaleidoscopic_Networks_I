"""Exact sample inequalities for the graded stars. This is not a trajectory simulation."""
from fractions import Fraction as Q
from pathlib import Path
import csv
def check(T,a,t):
    n=a*a
    m=[n**3,(n+1)**3-1][t]
    p=Q(1,n*n)
    X=(T/4-Q(1,a))*p
    s=n*X/m
    d=p/(2*n)
    V=(p+4*m*s)/n
    assert 0<X and 0<1-X-d
    assert V+2*s<1 and 2*s<d/2
    assert X/(1+s+X)>X-d/2
    assert p/4>m*s*(2*s+X)
    v=p-n*(d+2*s)-2*s-2*m*s*(V+2*s)
    assert v>0
    tmax=(2*X+d+2*s)/v
    assert tmax<T
    ratio=2*m*s*d*(1-X+X/m)/(p*p)
    assert ratio==X/p*(1-X+X/m) and ratio<T/4
    return dict(T=float(T),n=n,m=m,p=float(p),speed_lower_over_p=float(v/p),time_upper=float(tmax),
                Mh_over_p2=float(ratio),fraction_of_bound=float(4*ratio/T))
if __name__=='__main__':
    rows=[check(T,a,t) for T in [Q(1,4),Q(1),Q(3),Q(6)] for a in (100,500,1000) for t in [0,1]]
    with (Path(__file__).resolve().parents[1]/'data/graded.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Passed',len(rows),'rational lower-speed and time-bound tests.')
