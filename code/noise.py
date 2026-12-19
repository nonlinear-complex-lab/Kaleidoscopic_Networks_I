"""First exit under continuing thermal noise after noiseless training.

Run python code/noise.py after ensemble.py. Input files are ens_summary.csv
and ens_frozen.csv. The simulation is exact on the specified time grid up
to floating-point error. Crossings between observations may be missed.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv
import time
import numpy as np
import adaptive_network as net
from mixed import make_graph, SIZES,vec_mask

DATA=Path(__file__).resolve().parents[1]/'data'
INPUT=Path(os.getenv('KN_NOISE_INPUT',DATA))
SEED=1926841
ANGLE=np.array([net.direction(i) for i in range(0,360,15)])
LEVELS=np.array([1.e-4,1.e-3,1.e-2,.1])
DT=1/80
STRIDES=(4,2,1)
T=4
END=32
BLOCK=2

def read(name):
    with (INPUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (DATA/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def simulate(row,check=False):
    seed=int(row['seed'])
    n=int(row['N'])
    amp=float(row['amp'])
    p=make_graph(row['family'],*SIZES[n==64],seed)
    g=np.unpackbits(np.frombuffer(bytes.fromhex(row['mask']),np.uint8))[:len(p.i)].astype(bool)
    assert vec_mask(g)==row['mask']
    assert g.any()
    rest=net.equilibrium(p,g)
    assert rest.margin.min()>0
    hmin=np.min(p.k*(p.off**2-p.on**2)*.25)
    sigma=np.sqrt(LEVELS*hmin)
    A=net.stiffness(p,g)
    lam,V=np.linalg.eigh(A)
    E=V[p.i]-V[p.j]
    gaps=rest.X[p.i]-rest.X[p.j]
    radii=np.where(g,p.off,p.on)
    sign=np.where(g,1.,-1.)
    clearance=sign*(radii-np.linalg.norm(gaps,axis=1))
    # Exact linear response of every edge to the rectangular force.
    times=np.arange(1,round(END/DT)+1)*DT
    gain=(np.exp(-np.outer(np.maximum(times-T,0.),lam))*
          (-np.expm1(-np.outer(np.minimum(times,T),lam)))) @ ((V[p.ind]/lam*amp)[:,None]*E.T)
    # Test every deterministic direction, including possible inward minima.
    lower=np.minimum(0.,gain.min(axis=0))
    upper=np.maximum(0.,gain.max(axis=0))
    dot=ANGLE@gaps.T
    vertex=np.clip(-dot,lower,upper)
    d2=(gaps**2).sum(axis=1)
    d2ext=np.where(g,np.maximum(lower*(lower+2*dot),upper*(upper+2*dot)),
                   vertex*(vertex+2*dot))+d2
    slack=(sign*(radii-np.sqrt(np.maximum(d2ext,0.)))).min(axis=0)
    assert np.min(slack)>0
    # OU noise with D=1. Generate independent innovations in vertex space,
    # then rotate into the eigenbasis to reduce dependence on eigenvector signs.
    rng=np.random.default_rng([SEED,seed,round(amp*100),int(row['mask'],16)])
    m=round(BLOCK/DT)
    q=len(ANGLE)
    Y=np.zeros((2*q,n))
    decay=np.exp(-np.outer(np.arange(1,m+1)*DT,lam))
    sd=np.sqrt(-np.expm1(-2*DT*lam)/lam)
    factors=(sd/decay)[:,None,:]
    first=np.full((len(LEVELS),len(STRIDES),q),len(times)+1,dtype=int)
    # For each realization evaluate only edges that can reach a threshold
    # on the grid. The noise bound below is measured from the same draws.
    for start in range(0,len(times),m):
        Z=rng.standard_normal((m*2*q,n))@V
        Z=Z.reshape(m,2*q,n)
        Z*=factors
        Z[0]+=Y
        np.cumsum(Z,axis=0,out=Z)
        Z*=decay[:,None,:]
        Y=Z[-1].copy()
        U=(Z.reshape(-1,n)@V.T).reshape(m,q,2,n)
        # Upper bound on every sampled pair displacement (D=1).
        bound=2*np.sqrt(2.)*np.max(np.abs(U))
        near=slack if start*DT<T+4 else clearance-np.max(abs(gain[start:start+m]),axis=0)
        candidates=np.flatnonzero(near<bound*sigma[-1]+1.e-10)
        if check:
            candidates=np.arange(len(g))
        if not len(candidates):
            continue
        I=p.i[candidates]
        J=p.j[candidates]
        noise=U[...,I]-U[...,J]
        ref= np.moveaxis(gaps[candidates],0,1)[None,None,:,:]+(
            gain[start:start+m,candidates][:,None,None,:]*ANGLE[None,:,:,None])
        for l,scale in enumerate(sigma):
            if np.max(first[l])<=start:
                continue
            idx=np.flatnonzero(near[candidates]<bound*scale+1.e-10)
            if check:
                idx=np.arange(len(candidates))
            if not len(idx):
                continue
            ids=candidates[idx]
            if len(idx)==len(candidates):
                X=ref+scale*noise
            else:
                X=ref[...,idx]+scale*noise[...,idx]
            s=X[:,:,0]**2+X[:,:,1]**2
            violation=np.any((s-radii[ids]**2)*sign[ids]>0,axis=-1)
            for j,step in enumerate(STRIDES):
                v=violation[step-1::step]
                ix=np.where(v.any(axis=0),start+step*(1+np.argmax(v,axis=0)),len(times)+1)
                first[l,j]=np.minimum(first[l,j],ix)
    assert np.all(np.diff(first,axis=1)<=0)
    return hmin,slack.min(),first

def outputs(rows,summary):
    for j,row in enumerate(rows):
        t=time.time()
        seed=int(row['seed'])
        amp=float(row['amp'])
        trained=int(float(summary[seed,amp]['first_S'])>0)
        hmin,slack,first=simulate(row)
        for l,ratio in enumerate(LEVELS):
            for k,step in enumerate(STRIDES):
                u=first[l,k]*DT
                yield dict(**row,trained=trained,hmin=hmin,min_grid_slack=slack,
                    ratio=ratio,dt=step*DT,alive4=np.sum(u>4),alive8=np.sum(u>8),
                    alive32=np.sum(u>END),restricted_mean=np.mean(np.minimum(u,END)),
                    first_steps=' '.join(str(x) if x<=round(END/DT) else '-' for x in first[l,k]))
        if j%25==0:
            print('Masks',j+1,'last mask seconds',round(time.time()-t,3),flush=True)

def aggregate(paths,summary):
    out=[]
    for amp in (.6,.9,1.2):
        for group in ('all','trained'):
            networks=[r for (_,a),r in summary.items() if a==amp and
                      (group=='all' or float(r['first_S'])>0)]
            n=len(networks)
            unresolved=sum(float(r['unknown']) for r in networks)/n
            f=sum(float(r['frozen']) for r in networks)/n
            for ratio in LEVELS:
                for step in STRIDES:
                    rows=[r for r in paths if float(r['amp'])==amp and
                          (group=='all' or r['trained']) and r['dt']==step*DT and r['ratio']==ratio]
                    weights=np.array([float(r['weight']) for r in rows])
                    assert abs(weights.sum()/n-f)<1.e-10
                    weights/=weights.sum()
                    def mean(key):
                        return float(weights@np.array([r[key] for r in rows]))
                    s=mean('alive32')/len(ANGLE)
                    out.append(dict(amp=amp,group=group,networks=n,masks=len(rows),
                        ratio=ratio,dt=step*DT,known_frozen=f,unknown=unresolved,
                        conditional4=mean('alive4')/len(ANGLE),
                        conditional8=mean('alive8')/len(ANGLE),
                        conditional32=s,restricted_mean=mean('restricted_mean'),
                        joint32=f*s,joint32_plus_unknown=f*s+unresolved,
                        se_bound=np.linalg.norm(weights)/(2*np.sqrt(len(ANGLE)))))
    return out

def main():
    start=time.time()
    DATA.mkdir(exist_ok=True)
    masks=read('ens_frozen')
    summary={(int(r['seed']),float(r['amp'])):r for r in read('ens_summary')}
    assert len(masks)==716 and len(summary)==900
    paths=list(outputs(masks,summary))
    save('noise_exit',paths)
    out=aggregate(paths,summary)
    save('noise_summary',out)
    print('Seconds',round(time.time()-start,2),flush=True)

if __name__=='__main__':
    main()
