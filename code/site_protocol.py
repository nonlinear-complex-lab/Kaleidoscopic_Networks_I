"""Paired finite histories for random and fixed point actuation, without reset."""
import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[var]='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from flow import net, Pulse
from mixed import make_graph,FAMILIES,SIZES,vec_mask
import numpy as np,csv
ROOT=Path(__file__).resolve().parents[1]/'data'
def test(key):
    b,j,i=key
    seed=b*10000+j*1000+i
    p=make_graph(FAMILIES[j],*SIZES[b],seed)
    r=net.relax(p,p.g0)[0]
    rng=np.random.default_rng(520000+seed)
    angles=rng.integers(0,24,64)*15
    sites=rng.integers(0,len(p.K),64)
    results=[]
    for amp in [.6,.9,1.2]:
        for mode in ['fixed','uniform']:
            init=r
            seen={vec_mask(init.g)}
            S=[];D=[];errs=[];budget=[]; returns=0
            for t,theta in enumerate(angles):
                pn=p if mode=='fixed' else p._replace(ind=int(sites[t]))
                x=Pulse(pn,init,theta,T=4.,amp=amp,h=.025)
                if i%10==0:
                    y=Pulse(pn,init,theta,T=4.,amp=amp,h=.0125)
                    assert np.array_equal(y.g,x.g) and [e.edge for e in x.events]==[e.edge for e in y.events]
                    errs.extend([abs(e.end-f.end) for e,f in zip(x.events,y.events)])
                init=x.final
                code=vec_mask(x.g)
                returns+=int(x.D>0 and code in seen)
                seen.add(code);S.append(len(x.events));D.append(x.D);budget.append(x.error)
            results.append(dict(N=len(p.K),family=FAMILIES[j],seed=seed,amp=amp,mode=mode,
                S_first16=sum(S[:16]),S_last16=sum(S[-16:]),S_total=sum(S),D_total=sum(D),distinct=len(seen),
                returns=returns,active=sum(q>0 for q in S),audit=int(i%10==0),dt_error=max(errs+[0]),residual=max(budget)))
    return results
def main():
    keys=[(b,j,i) for i in range(50) for j in range(3) for b in range(2)]
    with ProcessPoolExecutor(int(os.environ.get("KN_WORKERS",2))) as pool, open(ROOT/'site_paths.csv','w',newline='') as fp:
        rows=[]
        for z,parts in enumerate(pool.map(test,keys)):
            if z==0:w=csv.DictWriter(fp,fieldnames=parts[0].keys());w.writeheader()
            w.writerows(parts);fp.flush();rows.extend(parts)
            if z%30==29:print('graphs',z+1,flush=True)
    assert len(rows)==1800
    print(max(r['dt_error'] for r in rows),max(r['residual'] for r in rows))
    for amp in [.6,.9,1.2]:
        for mode in ['fixed','uniform']:
            sel=[x for x in rows if x['amp']==amp and x['mode']==mode]
            print(amp,mode,np.mean([x['S_last16'] for x in sel])/16,np.mean([x['distinct'] for x in sel]))
if __name__=='__main__':main()
