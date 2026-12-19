"""The point-forced family approaching the constant 1/2 in the work bound."""
from rewrite import net, np, simulate, write_table

def trials():
    for p in [.1,.03,.01,.003,.001,.0003,.0001]:
        B=1./p
        k=p/(1.+p)
        m=net.Network(np.array([[0.,0.],[1.,0.]]),0,np.array([0]),np.array([1]),
                      np.array([1.,B]),np.array([k]),np.array([1-p+p*p]),
                      np.array([1-p*p]),np.array([[1.,-1.]]),np.array([False]))
        q=[net.equilibrium(m,np.array([g],bool)) for g in (0,1)]
        h=k*(m.off[0]**2-m.on[0]**2)/4
        assert abs(h/p**2-(2-5*p+2*p*p)/(4*(1+p)))<1e-10
        for a in (0,1):
            for b in (1,0):
                r=simulate(m,q[a],q[b],0 if b else 180,p,14.,0)
                lhs=q[b].energy-q[a].energy
                slack=abs(a-b)*(.5*p*p-h)-lhs
                if b!=a: assert slack>0
                yield dict(p=p,B=B,k=k,h=h,h_over_p2=h/p**2,initial=a,target=b,hold=14,
                           energy_increment=lhs,bound_slack=slack,**r)
if __name__=='__main__':write_table('sharp',trials())
