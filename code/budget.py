"""Reconstruct the energy of the 59-site front and bound dynamic radii in the five sinks."""
import numpy as np
import csv
from pathlib import Path
from flow import start, net
import paired_front as front
out=Path(__file__).resolve().parents[1]/'data'
ev,br=front.run()
y,_,_=front.sample(br,front.HOLD)
work=front.AMP*(front.X0[front.SITE]-y[front.SITE])
loss=front.energy(front.X0,front.plus,0)-front.energy(front.X1,~front.plus,0)
Q=0.
for j,b in enumerate(br):
    t=br[j+1].start-b.start if j+1<len(br) else np.inf
    Q+=.5*(b.e*(-np.expm1(-2*t*b.e)))@((b.vec**2).sum(axis=0))
J=front.h.sum()
assert abs(loss+work-J-Q)<5e-11
front.save(out/'front_budget.csv',[dict(work=work,resting_drop=loss,jumps=J,viscous=Q,residual=loss+work-J-Q)])
print(loss,work,J,Q)
p,r=start()
rows=[]
for row in csv.DictReader(open(out/'repeat_states.csv')):
    if float(row['amp'])!=.9 or int(row['menu'])!=24 or (int(row['state']) and int(row['frozen'])!=1):continue
    g=np.unpackbits(np.frombuffer(bytes.fromhex(row['mask']),np.uint8)).astype(bool)[:len(p.i)]
    x=net.equilibrium(p,g).X
    gap=abs(np.linalg.norm(p.inc@x,axis=1)-np.where(g,p.off,p.on))
    H=net.stiffness(p,g)
    d,V=np.linalg.eigh(H)
    co=(p.inc@V)*V[p.ind]/d
    best=np.zeros(len(g))
    n=2000
    for l in range(32):
        t=np.linspace(l,l+1,n+1)[:,None]
        val=(-np.expm1(-d*np.minimum(4,t)))*np.exp(-d*np.maximum(t-4.,0))
        best=np.maximum(best,np.max(abs(val@co.T),axis=0))
    upper=np.maximum(best+np.sqrt(2)*.5/n,np.sqrt(2)*np.exp(-28*p.K.min())/p.K.min())
    rows.append(dict(state=row['state'],static=row['rho'],dynamic_lower=min(gap/upper),dynamic_upper=min(gap/np.maximum(best,1e-300)),kmin=p.K.min()))
    print(rows[-1])
assert len(rows)==6
front.save(out/'repeat_radii.csv',rows)
