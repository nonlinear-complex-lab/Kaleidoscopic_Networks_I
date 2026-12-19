"""Verify first passages without modal accumulation or edge screening.

Run after noise.py. A direct physical-space recurrence replays the first
listed outcome in each size by family group. All time points are checked.
"""
import noise
import csv
import numpy as np
from scipy.linalg import expm

def inputs(name):
    with (noise.DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def replay(r):
    amp=float(r['amp'])
    seed=int(r['seed'])
    n=int(r['N'])
    p=noise.make_graph(r['family'],*noise.SIZES[n==64],seed)
    g=np.unpackbits(np.frombuffer(bytes.fromhex(r['mask']),np.uint8))[:len(p.i)].astype(bool)
    rest=noise.net.equilibrium(p,g)
    H=noise.net.stiffness(p,g)
    P=expm(-noise.DT*H)
    B=np.linalg.solve(H,np.eye(n)-P)
    cov=np.linalg.solve(H,np.eye(n)-P@P)
    eigen,V=np.linalg.eigh(cov)
    assert eigen.min()>0
    root=(V*np.sqrt(eigen))@V.T
    rng=np.random.default_rng([noise.SEED,seed,round(amp*100),int(r['mask'],16)])
    q=len(noise.ANGLE)
    press=amp*noise.ANGLE[:,:,None]*B[p.ind]
    hmin=np.min(p.k*(p.off**2-p.on**2)/4)
    rad2=np.where(g,p.off,p.on)**2
    sign=np.where(g,1.,-1.)
    scales=np.sqrt(noise.LEVELS*hmin)[:,None,None,None]
    last=round(noise.END/noise.DT)
    first=np.full((len(noise.LEVELS),len(noise.STRIDES),q),last+1)
    x=np.zeros((len(noise.LEVELS),q,2,n))
    for step in range(1,last+1):
        x=x@P+scales*(rng.standard_normal((q,2,n))@root)
        if step<=round(noise.T/noise.DT):
            x+=press
        y=x+rest.X.T
        gaps=y[...,p.i]-y[...,p.j]
        d2=gaps[:,:,0]**2+gaps[:,:,1]**2
        hits=np.any((d2-rad2)*sign>0,axis=-1)
        for j,s in enumerate(noise.STRIDES):
            if step%s==0:
                first[:,j]=np.minimum(first[:,j],np.where(hits,step,last+1))
    return first

def main():
    table=inputs('noise_exit')
    assert len(table)==716*len(noise.LEVELS)*len(noise.STRIDES)
    done=set()
    for x in table:
        group=(x['N'],x['family'])
        if group in done:
            continue
        done.add(group)
        observed=replay(x)
        compare=[r for r in table if (r['seed'],r['amp'],r['mask'])==(x['seed'],x['amp'],x['mask'])]
        assert len(compare)==len(noise.LEVELS)*len(noise.STRIDES)
        for r in compare:
            i=list(noise.LEVELS).index(float(r['ratio']))
            j=noise.STRIDES.index(round(float(r['dt'])/noise.DT))
            wanted=np.array([int(t) if t!='-' else round(noise.END/noise.DT)+1
                             for t in r['first_steps'].split()])
            assert np.array_equal(observed[i,j],wanted)
        print('Verified physical-space replay',group,x['seed'],x['amp'],flush=True)
    assert len(done)==6
    sums=inputs('noise_summary')
    assert len(sums)==3*2*len(noise.LEVELS)*len(noise.STRIDES)
    for group in ('all','trained'):
        fine=[r for r in sums if r['group']==group and float(r['dt'])==noise.DT]
        mid=[r for r in sums if r['group']==group and float(r['dt'])==2*noise.DT]
        for z in ('conditional32','restricted_mean','joint32'):
            gaps=[float(m[z])-float(f[z]) for f,m in zip(fine,mid,strict=True)]
            assert min(gaps)>-1.e-12
            print(group,z,'maximum decrease after refinement',max(gaps))
if __name__=='__main__':
    main()
