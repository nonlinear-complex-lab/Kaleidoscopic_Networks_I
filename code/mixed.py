"""Directional mixed-edge ensembles for Paper I. Python + NumPy.
Run python mixed.py. No external files or nonstandard dependencies besides
NumPy and the included adaptive_network.py. Outputs go in ../data/.

Primary design: each geometry x size gets 50 networks with distinct seeds;
the same graph and pre-pulse equilibrium are reused across directions,
priorities and amplitude variations. Bootstrap resampling unit = network.
The direction offset is an angular-grid sensitivity check, not new networks.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import csv
from pathlib import Path
import numpy as np
import adaptive_network as kn

OUT=Path(__file__).resolve().parents[1]/'data'
NGRAPH=50
NBOOT=10000
PRIORITIES=('largest','first','last')
FAMILIES=('triangular','spatial','nonspatial')
SIZES=((6,5),(8,8))

def make_graph(family,nx,ny,seed):
    if family=='triangular':
        return kn.build(seed,nx,ny)
    n=nx*ny
    rng=np.random.default_rng(seed)
    # i.i.d. area-uniform anchors in a disk. Different radii keep
    # typical candidate lengths of order unity in the two ensembles.
    radius=np.sqrt(n/np.pi) if family=='spatial' else 1.
    angles=rng.uniform(0,2*np.pi,n)
    a=(radius*np.sqrt(rng.random(n)))[:,None]*np.column_stack((np.cos(angles),np.sin(angles)))
    if family=='spatial':
        d2=((a[:,None]-a[None,:])**2).sum(axis=2)
        j4=np.argsort(d2,axis=1)[:,1:5]
        mask=np.zeros((n,n),dtype=bool)
        mask[np.arange(n)[:,None],j4]=True
        i,j=np.where(np.triu(mask|mask.T,1))
        driven=int(np.argmin((a*a).sum(axis=1)))
    elif family=='nonspatial':
        # Uniform fixed-m simple graph without connectivity conditioning.
        m=(nx-1)*ny+(ny-1)*(2*nx-1)
        u,v=np.triu_indices(n,1)
        idx=np.sort(rng.choice(len(u),size=m,replace=False))
        i,j=u[idx],v[idx]
        driven=0
    else:
        raise ValueError(family)
    m=len(i)
    kappa=rng.uniform(.6,1.4,n)
    w=rng.uniform(.25,.80,m)
    on=rng.uniform(.55,.95,m)
    off=on+rng.uniform(.05,.21,m)
    g0=rng.random(m)<.52
    return kn.Network(a,driven,i,j,kappa,w,on,off,np.eye(n)[i]-np.eye(n)[j],g0)

def vec_mask(g):
    return np.packbits(g).tobytes().hex()

def trials(p,rest,gid,family,seed):
    """One graph. Keep each priority trace and the matched comparisons."""
    n,m=len(p.K),len(p.k)
    d=p.inc@rest.X
    rhs=np.eye(n)[p.ind]
    q=p.inc@np.linalg.solve(kn.stiffness(p,rest.g),rhs)
    base=dict(family=family,N=n,network=gid,seed=seed,site=p.ind+1,M=m,
              bonds_before=int(rest.g.sum()),initial_mask=vec_mask(rest.g))
    scans=[(.9,0.)]
    if n==30:
        scans.extend([(.6,0.),(1.2,0.),(.9,7.5)])
    for amplitude,offset in scans:
        for degree in np.arange(0,360,15)+offset:
            v=kn.direction(degree)
            # Threshold is a first entrance during a monotone ramp.
            # Eligibility at a finite step instead uses the endpoint.
            alpha,edge=kn.first_threshold(p,rest,degree)
            dv=q[:,None]*v
            def eligible(a):
                r2=((d+a*dv)**2).sum(axis=1)
                return np.where(rest.g,r2>p.off**2,r2<p.on**2)
            predicted=eligible(amplitude)
            initial=int(predicted.sum())
            ramp_hit=int(alpha<amplitude)
            if np.isfinite(alpha):
                # Independent linear solves on both sides of the threshold.
                # For an entry, avoid jumping through the entire open ball.
                epsilon=alpha*1e-6
                if not rest.g[edge]:
                    center=-float(d[edge]@v)/q[edge]
                    epsilon=min(epsilon,.5*(center-alpha))
                assert epsilon>0
                pre=kn.equilibrium(p,rest.g,(alpha-epsilon)*v)
                post=kn.equilibrium(p,rest.g,(alpha+epsilon)*v)
                assert pre.margin.min()>=0 and post.margin[edge]<0
            else:
                assert initial==0
            assert not initial or ramp_hit
            rows=[]
            for priority in PRIORITIES:
                final,loaded,up,down=kn.pulse(p,rest,degree,amplitude,priority)
                assert initial==(up[0].eligible if up else 0)
                if up:
                    assert predicted[up[0].edge]
                off=int((rest.g&~final.g).sum())
                on=int((~rest.g&final.g).sum())
                load_on=sum(evt.added for evt in up)
                release_on=sum(evt.added for evt in down)
                D=on+off
                S=len(up)+len(down)
                assert S>=D and (S-D)%2==0
                assert (S>0)==bool(initial)
                rows.append(dict(**base,amplitude=amplitude,offset=offset,angle=degree,
                    priority=priority,alpha_ramp=alpha,
                    ramp_first=p.label(edge) if edge is not None else '-',
                    ramp_hit=ramp_hit,step_hit=int(initial>0),
                    initial_eligible=initial,
                    step_first=p.label(up[0].edge) if up else '-',
                    S_load=len(up),S_release=len(down),S=S,D=D,
                    load_formed=load_on,load_broken=len(up)-load_on,
                    release_formed=release_on,release_broken=len(down)-release_on,
                    net_formed=on,net_broken=off,
                    loaded_mask=vec_mask(loaded.g),final_mask=vec_mask(final.g)))
            nend=len({r['final_mask'] for r in rows})
            nload=len({r['loaded_mask'] for r in rows})
            for row in rows:
                row.update(n_final_masks=nend,n_load_masks=nload)
            yield rows

def metrics(r):
    single=r['initial_eligible']==1
    s=r['S_load']
    d=r['D']
    changed=r['n_final_masks']>1
    # Entries are numerators. Default denominator is all 24 directions.
    return dict(hit=s>0,single=single,single_load_multi=single and s>1,
                single_total_multi=single and r['S']>1,
                mixed_load=r['load_formed']>0 and r['load_broken']>0,
                mixed_net=r['net_formed']>0 and r['net_broken']>0,
                release=r['S_release']>0,net_changed=d>0,returns=s>0 and d==0,
                priority_final=changed,priority_loaded=r['n_load_masks']>1,
                priority_single=changed and single,
                ramp_only=r['ramp_hit'] and not r['step_hit'],
                ramp_hit=r['ramp_hit'],step_only=r['step_hit'] and not r['ramp_hit'],
                first_diff=s>0 and r['ramp_first']!=r['step_first'],
                S_load=s,S_release=r['S_release'],S=r['S'],D=d,
                all=1)

def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(records):
    summ=[]
    for key,data in records.items():
        assert len(data)==NGRAPH
        names=list(data[0])
        mat=np.array([[d[k] for k in names] for d in data],dtype=float)
        sums=mat.sum(axis=0)
        # Network-level sums resampled with replacement. Direction-level
        # counts are never resampled independently. Repeat the weight matrix
        # across paired amplitudes, direction grids and priorities.
        weights=np.random.default_rng(20261219).multinomial(
            NGRAPH,np.ones(NGRAPH)/NGRAPH,size=NBOOT)
        boots=weights@mat
        pairs=[(k,'all') for k in names if k!='all']+[
            ('single_load_multi','single'),('single_total_multi','single'),
            ('priority_single','single'),('priority_final','hit'),
            ('first_diff','hit'),('ramp_only','ramp_hit'),('mixed_load','hit'),
            ('mixed_net','hit'),('returns','hit')]
        for num,den in pairs:
            a,b=names.index(num),names.index(den)
            ok=boots[:,b]>0
            ci=np.percentile(boots[ok,a]/boots[ok,b],[2.5,97.5])
            family,n,amp,offset,priority=key
            summ.append(dict(family=family,N=n,amplitude=amp,offset=offset,
                             priority=priority,metric=num,base=den,
                             numerator=int(sums[a]),denominator=int(sums[b]),
                             estimate=sums[a]/sums[b],ci025=ci[0],ci975=ci[1],
                             bootstrap_samples=int(ok.sum())))
    write('mixed_summary.csv',summ)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records={}
    descriptor=[]
    with (OUT/'mixed.csv').open('w',newline='',encoding='utf8') as f:
        writer=None
        for block,(nx,ny) in enumerate(SIZES):
            n=nx*ny
            for kind,family in enumerate(FAMILIES):
                for gid in range(NGRAPH):
                    seed=10000*block+1000*kind+gid
                    p=make_graph(family,nx,ny,seed)
                    rest,_=kn.relax(p,p.g0)
                    cnt={}
                    for rows in trials(p,rest,gid,family,seed):
                        if writer is None:
                            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                            writer.writeheader()
                        writer.writerows(rows)
                        for r in rows:
                            key=family,n,r['amplitude'],r['offset'],r['priority']
                            report=metrics(r)
                            tally=cnt.setdefault(key,dict.fromkeys(report,0))
                            for name,val in report.items():
                                tally[name]+=int(val)
                    for key,tally in cnt.items():
                        assert tally['all']==24
                        records.setdefault(key,[]).append(tally)
                        descriptor.append(dict(family=family,N=n,network=gid,seed=seed,
                                amplitude=key[2],offset=key[3],priority=key[4],**tally))
                print(family,n,'complete',flush=True)
    write('mixed_networks.csv',descriptor)
    summarize(records)

if __name__=='__main__':
    main()
