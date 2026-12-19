"""Extra checks for the k-arm family. Run register.py first."""
import csv
from pathlib import Path
import numpy as np
from register import Pulse, net, parameters, trials, build, mask

def main():
    path = Path(__file__).resolve().parents[1]/'data'/'register.csv'
    with path.open() as f:
        rows = list(csv.DictReader(f))
    err = 0.
    total = 0
    for k in (3,4):
        for m in (2,4):
            table = [x for x in rows if int(x['k'])==k and int(x['m'])==m]
            for x,y in zip(table,trials(k,m,.0125),strict=True):
                for j in ('start_mask','final_mask','ray','flow_load','flow_release','flow_D'):
                    assert int(x[j])==y[j]
                if y['flow_D']:
                    for j in ('first','last'):
                        err = max(err,abs(float(x[j])-y[j]))
            p = build(k,m)
            amp,_,_,T = parameters(k,m)
            a = 1-np.cos(np.pi/k)
            angle_limit = np.rad2deg(2*np.arcsin(a/16))
            for b in range(1<<k):
                r = net.equilibrium(p,mask(p,k,m,b))
                for i in range(k):
                    offsets = (-.99999*angle_limit,.99999*angle_limit,180/k)
                    for shift in offsets:
                        angle = 360*i/k+shift
                        target = b if shift==180/k else b | (1<<i)
                        goal = mask(p,k,m,target)
                        final,_,_,_ = net.pulse(p,r,angle,amp)
                        s = Pulse(p,r,angle,amp,T=T,h=.025,tail=28+4*m)
                        assert np.array_equal(final.g,goal) and np.array_equal(s.g,goal)
                        assert len(s.events)==s.D
                        total += 1
    print('Refined central-ray tests',len(rows),'max first/last shift',err)
    print('Tests near sufficient sector limits and on bisectors per protocol',total)
if __name__=='__main__':
    main()
