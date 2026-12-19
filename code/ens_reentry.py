"""Angular refinement for a selected spatial graph exhibiting re-entry.

Seed 1041 was selected after examining the 300 profiles. It is an example,
not a new random sample. This check tests finite menus only.
"""
import csv
import ensemble as en
import adaptive_network as net
import numpy as np

def main():
    p=en.make_graph('spatial',6,5,1041)
    initial=net.relax(p,p.g0)[0].g.tobytes()
    rows=[]
    for count in (24,48,360):
        angles=np.array([net.direction(i*360/count) for i in range(count)])
        run=en.solver(p,h=.0125,angles=angles)
        for a in (.6,.85,.9,.95,1.,1.2):
            record,frozen=en.enumerate_kernel(run,initial,a)
            row=dict(N=30,family='spatial',seed=1041,amp=a,directions=count,
                     **record,frozen_masks=' '.join(m for m,w in frozen),
                     frozen_weights=' '.join(str(w) for m,w in frozen))
            print(row,flush=True)
            rows.append(row)
    with (en.OUT/'ens_reentry.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
