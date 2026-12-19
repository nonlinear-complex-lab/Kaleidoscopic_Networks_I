"""Check all first pulses at 0.90 against the previous atlas and all
enumerated transitions on the first seed of each stratum at h=.0125.
The reference solver uses a fixed temporal mesh, no angular screening,
separate equilibrium solves and an energy-balance test on every pulse.
"""
import csv,time
import ensemble as en
from flow import Pulse
from mixed import vec_mask
import numpy as np
import adaptive_network as net

def main():
    start=time.time()
    with (en.OUT/'flow_ensemble.csv').open() as fp:
        archive={(int(r['seed']),int(r['angle'])):(r['end_mask'],int(r['S_on'])+int(r['S_off'])) for r in csv.DictReader(fp)}
    assert len(archive)==7200
    checks=[]
    for b in range(2):
        for j in range(3):
            for s in range(50):
                seed=b*10000+j*1000+s
                p=en.make_graph(en.FAMILIES[j],*en.SIZES[b],seed)
                initial=net.relax(p,p.g0)[0].g.tobytes()
                row=en.solver(p)(initial,.9)
                for i,(m,a) in enumerate(row):
                    assert archive[seed,15*i]==(vec_mask(np.frombuffer(m,bool)),a)
    print('All 7200 initial masks and counts agree.',flush=True)
    for b in range(2):
        for j in range(3):
            seed=b*10000+j*1000
            p=en.make_graph(en.FAMILIES[j],*en.SIZES[b],seed)
            initial=net.relax(p,p.g0)[0].g.tobytes()
            run=en.solver(p)
            for point in range(6,31):
                a=point/20.
                r=dict(N=len(p.K),family=en.FAMILIES[j],seed=seed,amp=a,directions=0,
                       different_mask=0,different_count=0,max_balance_error=0.)
                def check(key,amp):
                    rest=net.equilibrium(p,np.frombuffer(key,bool))
                    row=run(key,amp)
                    for i,(m,n) in enumerate(row):
                        ref=Pulse(p,rest,15*i,amp=amp,T=4.,h=.0125)
                        r['directions']+=1
                        r['different_mask']+=int(ref.g.tobytes()!=m)
                        r['different_count']+=int(len(ref.events)!=n)
                        r['max_balance_error']=max(r['max_balance_error'],ref.error)
                    return row
                en.enumerate_kernel(check,initial,a)
                checks.append(r)
                print(round(time.time()-start,1),r,flush=True)
    with (en.OUT/'ens_validation.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=checks[0]);w.writeheader();w.writerows(checks)
    print('Totals',sum(r['directions'] for r in checks),
          sum(r['different_mask'] for r in checks),sum(r['different_count'] for r in checks))
if __name__=='__main__':main()
