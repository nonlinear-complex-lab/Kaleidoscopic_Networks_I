"""Match identical frozen outcomes of two independent training histories.

Use only known endpoints shared by both searches, irrespective of whether
they were already silent at preparation. Conditional on this match the
weights are proportional to the product of the two probabilities of entry.
Run after noise.py.
"""
from itertools import combinations
import noise
import numpy as np

def main():
    with (noise.DATA/'noise_exit.csv').open() as f:
        rows=list(noise.csv.DictReader(f))
    pairs=[]
    for ratio in noise.LEVELS:
        for stride in noise.STRIDES:
            dt=noise.DT*stride
            cases={(int(r['seed']),r['mask'],float(r['amp'])):r for r in rows
                   if float(r['ratio'])==ratio and float(r['dt'])==dt}
            for a,b in combinations((.6,.9,1.2),2):
                matched=[]
                for (seed,mask,p),x in cases.items():
                    if p!=a or (seed,mask,b) not in cases:
                        continue
                    y=cases[seed,mask,b]
                    matched.append((seed,float(x['weight'])*float(y['weight']),
                                    float(x['alive32'])/24,float(y['alive32'])/24,
                                    float(x['restricted_mean']),float(y['restricted_mean'])))
                table=np.array(matched)
                mass=table[:,1].sum()
                w=table[:,1]/mass
                left,right,l1,l2=w@table[:,2:]
                pairs.append(dict(amp1=a,amp2=b,ratio=ratio,dt=dt,
                    networks=len(set(table[:,0])),masks=len(table),
                    resolved_same_mass=mass/300,survival1=left,survival2=right,
                    difference=right-left,restricted1=l1,restricted2=l2,
                    difference_se_bound=np.linalg.norm(w)/np.sqrt(2*len(noise.ANGLE))))
                if dt==noise.DT:
                    print(a,b,ratio,len(matched),left,right)
    noise.save('noise_pairs',pairs)

if __name__=='__main__':
    main()
