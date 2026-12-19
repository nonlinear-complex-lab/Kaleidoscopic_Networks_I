"""Finite arithmetic checks for Proposition 2.1. No numerical solver is needed."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from csv import DictReader

def integral(q,a,b,c):
    # Integral of (qs/2-c)^2 by its polynomial primitive.
    return q*q*(b**3-a**3)/12 - q*c*(b*b-a*a)/2 + c*c*(b-a)

def g(t,d):
    return t/4-t**3/(48*4**d*(1+t)**2)

def check():
    count=0
    for d in range(6):
        K=2**d
        for q,t in product(map(Q,['0','1/5','3','17/2']),map(Q,['1/8','1','3','99'])):
            for widths in [[1]*K,list(range(1,K+1))]:
                a=Q(0)
                total=Q(0)
                for w in widths:
                    b=a+t*w/sum(widths)
                    c=q*(a+b)/4
                    optimum=integral(q,a,b,c)
                    assert optimum==q*q*(b-a)**3/48
                    assert integral(q,a,b,c+Q(1,9))==optimum+(b-a)/81
                    total+=optimum
                    a=b
                bound=q*q*t**3/(48*K**2)
                assert a==t and total>=bound
                assert (total==bound)==(not q or len(set(widths))==1)
                assert q*q*(t/4-g(t,d))==bound/(1+t)**2
                assert 0<g(t,d)<t/4 and t*t*(3+t)<(1+t)**3
                count+=1
    n=0
    for d in range(6):
        for mask in product((0,1),repeat=d):
            for anchor in (Q(1),Q(17,3)):
                # Two permanent springs and d candidates.
                edges=[Q(1,3),Q(70)]+[Q(a*(j+1),13) for j,a in enumerate(mask)]
                lam=anchor+sum(edges)
                row=[lam]+[-x for x in edges]
                assert sum(row)==anchor and sum(x*x for x in row)<=2*lam**2
                # Project one scalar force balance after an integrated velocity error.
                x=[Q(i-2,3) for i in range(len(row))]
                R=[Q((-1)**i,i+4) for i in range(len(row))]
                dot=lambda z:sum(a*b for a,b in zip(row,z))
                q,s,h=Q(1,5),Q(5,3),Q(2,7)
                c=(anchor*h-dot(x)+q/2)/lam
                z=[a+s*b for a,b in zip(x,R)]
                z[0]+=q*s/2
                r=anchor*h-dot(z)+q/2
                assert q*s/2-c==-(r+s*dot(R))/lam
                assert dot(R)**2<=2*lam**2*sum(v*v for v in R)
                n+=1
    with (Path(__file__).resolve().parents[1]/'data'/'remote.csv').open() as fp:
        rows=list(DictReader(fp))
    assert len(rows)==4
    for row in rows:
        assert Q(row['switches_per_reversal'])*Q(row['h_min']) <= Q(row['p'])**2*g(Q(row['T']),0)
    print('Passed',count,'partitions,',n,'actuator rows and',len(rows),'tree comparisons.')

if __name__=='__main__':
    check()
