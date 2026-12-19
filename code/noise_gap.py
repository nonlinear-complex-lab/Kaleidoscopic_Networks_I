"""Repeat noisy probes at a common ratio D / resting energy clearance.

Run after noise.py. The Gaussian innovations for each endpoint and direction
are identical to those used at common D/hmin. Physical-coordinate replays
independently verify the grid calculation for the first endpoint of each cell.
"""
import os
from concurrent.futures import ProcessPoolExecutor
import noise
import audit_noise
from noise import np

RATIO=np.array([.01,.1,.25,.5])

def experiment(args):
    row,do_audit=args
    seed,n=int(row['seed']),int(row['N'])
    p=noise.make_graph(row['family'],*noise.SIZES[n==64],seed)
    g=np.unpackbits(np.frombuffer(bytes.fromhex(row['mask']),np.uint8))[:len(p.i)].astype(bool)
    assert noise.vec_mask(g)==row['mask']
    rest=noise.net.equilibrium(p,g)
    assert rest.margin.min()>0
    H=noise.net.stiffness(p,g)
    V=np.linalg.inv(H)
    compliance=V[p.i,p.i]+V[p.j,p.j]-2*V[p.i,p.j]
    gaps=rest.X[p.i]-rest.X[p.j]
    lengths=np.linalg.norm(gaps,axis=1)
    radii=np.where(g,p.off,p.on)
    costs=(lengths-radii)**2/(2*compliance)
    e=int(costs.argmin())
    barrier=costs[e]
    assert barrier>0 and lengths[e]>0
    # Constrained minimizer at the limiting edge.
    direction=gaps[e]/lengths[e]
    displacement=(radii[e]-lengths[e])*direction
    Y=(V[:,p.i[e]]-V[:,p.j[e]])[:,None]*displacement[None,:]/compliance[e]
    Z=rest.X+Y
    slack=np.where(g,1.,-1.)*(radii-np.linalg.norm(Z[p.i]-Z[p.j],axis=1))
    assert abs(slack[e])<1.e-12 and min(slack)>-1.e-12
    assert np.isclose(.5*np.sum(Y*(H@Y)),barrier,rtol=1.e-11,atol=1.e-25)
    hmin=np.min(p.k*(p.off**2-p.on**2)*.25)
    # noise.simulate uses D/hmin, so convert the desired ratio per mask.
    original=noise.LEVELS
    noise.LEVELS=RATIO*(barrier/hmin)
    try:
        h,_,first=noise.simulate(row)
        assert h==hmin
        if do_audit:
            check=audit_noise.replay(row)
            assert np.array_equal(first,check)
    finally:
        noise.LEVELS=original
    return dict(**row,limiting_edge=e,occupied=int(g[e]),clearance=abs(lengths[e]-radii[e]),
            compliance=compliance[e],energy_clearance=barrier,hmin=hmin,barrier_over_h=barrier/hmin,
            direct_audit=int(do_audit)),first

def main():
    masks=noise.read('ens_frozen')
    summary={(int(r['seed']),float(r['amp'])):r for r in noise.read('ens_summary')}
    args=[];cells=set()
    for row in masks:
        key=(row['N'],row['family'])
        args.append((row,key not in cells))
        cells.add(key)
    assert len(masks)==716 and len(summary)==900 and len(cells)==6
    diagnostics=[];paths=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('KN_WORKERS',2))) as pool:
        for j,(r,first) in enumerate(pool.map(experiment,args)):
            if j%50==0:print('Mask',j+1,flush=True)
            key=(int(r['seed']),float(r['amp']))
            trained=int(float(summary[key]['first_S'])>0)
            diagnostics.append(dict(**r,trained=trained))
            for l,ratio in enumerate(RATIO):
                for k,step in enumerate(noise.STRIDES):
                    u=first[l,k]*noise.DT
                    paths.append(dict(**masks[j],trained=trained,ratio=ratio,dt=step*noise.DT,
                        D=r['energy_clearance']*ratio,
                        alive4=np.sum(u>4),alive8=np.sum(u>8),alive32=np.sum(u>noise.END),
                        restricted_mean=np.mean(np.minimum(u,noise.END)),
                        first_steps=' '.join(str(x) if x<=round(noise.END/noise.DT) else '-' for x in first[l,k])))
    noise.save('noise_gap',diagnostics)
    noise.save('noise_gap_exit',paths)
    original=noise.LEVELS
    noise.LEVELS=RATIO
    try:
        out=noise.aggregate(paths,summary)
    finally:
        noise.LEVELS=original
    for z in out:
        a=z['amp']
        group=[r for r in diagnostics if float(r['amp'])==a and
               (z['group']=='all' or r['trained'])]
        w=np.array([float(r['weight']) for r in group])
        y=np.array([r['barrier_over_h'] for r in group])
        ix=y.argsort()
        q=y[ix][np.searchsorted(np.cumsum(w[ix]),w.sum()*np.array([.10,.25,.50,.75,.90]))]
        for k,v in zip([10,25,50,75,90],q):
            z['barrier_over_h_q'+str(k)]=v
        z['barrier_below_h001']=w[y<.01].sum()/w.sum()
        if z['dt']==noise.DT and z['group']=='all':
            print(a,z['ratio'],z['conditional32'],z['joint32'],q,z['barrier_below_h001'])
    noise.save('noise_gap_summary',out)
    print('All six direct replays agree.')
if __name__=='__main__':
    main()
