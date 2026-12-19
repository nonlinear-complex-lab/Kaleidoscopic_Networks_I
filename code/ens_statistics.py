"""Descriptive analyses of the matched 300-network finite-menu experiment.

The estimated probability for each graph integrates over all iid choices
in the 24-direction menu. Only networks are resampled (within strata).
Unknown mass exits the enumerated part of the transition graph. Bounds
condition on the numerical event finder and do not enclose time-grid error.
"""
import csv,os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from mixed import FAMILIES,SIZES,make_graph
OUT=Path(__file__).resolve().parents[1]/'data'
P=np.arange(6,31)/20.
NBOOT=10000
def export(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def read(prefix):
    for suffix in ('','_extra'):
        with (OUT/(prefix+suffix+'.csv')).open() as inp:
            yield from csv.DictReader(inp)
def extrema(lo,hi):
    """Lower and upper enclosures for the largest drop followed by
    a rebound. Include a middle point only when it is strictly interior.
    The negative of a curve gives the corresponding peak statistic.
    """
    def height(outer,center):
        af=np.maximum.accumulate(outer,axis=1)[:,:-2]
        ab=np.maximum.accumulate(outer[:,::-1],axis=1)[:,::-1][:,2:]
        return np.maximum(0,np.minimum(af,ab)-center[:,1:-1]).max(axis=1)
    return height(lo,hi),height(hi,lo)
def main():
    cases=[(b,j,b*10000+j*1000+s) for b in range(2) for j in range(3) for s in range(50)]
    rows={(int(m['seed']),float(m['amp'])):m for m in read('ens_summary')}
    assert len(rows)==len(cases)*len(P)
    masks={key:[] for key in rows}
    for m in read('ens_frozen'):
        masks[int(m['seed']),float(m['amp'])].append(float(m['weight']))
    for key,row in rows.items():
        assert abs(sum(masks[key])-float(row['frozen']))<1.e-8
        assert len(masks[key])==int(row['n_frozen'])
    def collect(key):
        return np.array([[float(rows[s,p][key]) for p in P] for b,j,s in cases])
    L=collect('frozen').clip(0.,1.)
    U=(L+collect('unknown')).clip(0.,1.)
    assert abs(U+collect('active')-1).max()<1.e-8
    complete=(collect('complete')==1)
    cls=collect('closed')
    initial=(collect('first_S')==0.)
    assert (L[initial]==1.).all()
    lowS=collect('mean_S_known')
    h=[]
    for b,j,s in cases:
        p=make_graph(FAMILIES[j],*SIZES[b],s)
        h.append((p.k*(p.off**2-p.on**2)/4.).min())
    # In a closed class the mean unloaded energy change vanishes. The
    # energy inequality bounds its switch rate by p^2*T/(4*h_min), T=4.
    highS=lowS+(U-L)*P[None,:]**2/np.array(h)[:,None]
    rng=np.random.default_rng(4127308)
    counts=np.hstack([rng.multinomial(50,np.ones(50)/50,size=NBOOT) for _ in range(6)])
    lb=np.quantile(counts@L/300.,.025,axis=0)
    ub=np.quantile(counts@U/300.,.975,axis=0)
    curves=[]
    for i,a in enumerate(P):
        ok=complete[:,i]
        r=dict(amp=a,complete=int(ok.sum()),initial_silent=int(initial[:,i].sum()),
               frozen_lo=L[:,i].mean(),frozen_hi=U[:,i].mean(),boot_lo=lb[i],boot_hi=ub[i],
               frozen_complete=L[ok,i].mean(),activity_complete=lowS[ok,i].mean(),
               closed_complete=cls[ok,i].mean(),closed_max_complete=int(cls[ok,i].max()),
               multiple_closed_complete=int((cls[ok,i]>1).sum()),activity_lo=lowS[:,i].mean(),
               activity_hi=highS[:,i].mean())
        # Empirical quantile bounds via order statistics. On censored
        # graphs there is at least one closed class in the full kernel.
        for name,x,y in [('activity',lowS[:,i],highS[:,i]),
                          ('closed',np.maximum(cls[:,i],1),np.where(ok,cls[:,i],np.inf))]:
            for q in (25,50,75,90):
                k=3*q-1
                r[name+'_q'+str(q)+'_lo']=np.sort(x)[k]
                r[name+'_q'+str(q)+'_hi']=np.sort(y)[k]
        curves.append(r)
    export('ens_curve',curves)
    strata=[]
    for b,size in enumerate(SIZES):
        for j,family in enumerate(FAMILIES):
            selected=np.array([bb==b and jj==j for bb,jj,s in cases])
            for i,a in enumerate(P):
                ok=selected & complete[:,i]
                strata.append(dict(N=np.prod(size),family=family,amp=a,graphs=int(selected.sum()),
                                   complete=int(ok.sum()),initial_silent=int(initial[selected,i].sum()),
                                   frozen_lo=L[selected,i].mean(),frozen_hi=U[selected,i].mean(),
                                   frozen_complete=L[ok,i].mean(),activity_complete=lowS[ok,i].mean(),
                                   closed_complete=cls[ok,i].mean()))
    export('ens_strata',strata)
    # First sampled amplitudes at or below each probability threshold,
    # with no interpolation or monotonicity assumption.
    def first(arr,q):
        x=np.flatnonzero(arr.mean(axis=0)<=q)
        return P[x[0]] if len(x) else np.inf
    cuts=[]
    for q in (.75,2/3,.6,.5,.4,1/3,.25):
        cuts.append(dict(level=q,first_lo=first(L,q),first_hi=first(U,q)))
    export('ens_crossings',cuts)
    valley_lo,valley_hi=extrema(L,U)
    peak_lo,peak_hi=extrema(-U,-L)
    rebound=[]
    for i,(b,j,s) in enumerate(cases):
        rebound.append(dict(N=np.prod(SIZES[b]),family=FAMILIES[j],seed=s,
                            complete=int(complete[i].all()),valley_lo=valley_lo[i],
                            valley_hi=valley_hi[i],peak_lo=peak_lo[i],peak_hi=peak_hi[i],
                            turn_lo=max(valley_lo[i],peak_lo[i]),
                            turn_hi=max(valley_hi[i],peak_hi[i])))
    export('ens_turns',rebound)
    print('Number of graph-amplitude pairs',len(rows))
    print('Completed pairs',int(complete.sum()),'Complete profiles',int(complete.all(1).sum()))
    print('Pre-pulse mask rows',int(collect('processed').sum()))
    for q in (1.e-8,.05,.1,.25,.5):
        print('Height >',q,'counts [lo,hi]',
              [[sum(int(r[t+'_'+m]>max(1.e-8,q+1.e-10)) for r in rebound) for m in ('lo','hi')] for t in ('valley','peak','turn')])
    print('Crossings',cuts)
if __name__=='__main__':main()
