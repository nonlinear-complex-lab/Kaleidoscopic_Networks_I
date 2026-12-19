"""Repeated pulses from the exact relaxed endpoint of the preceding pulse.

At each amplitude, the initial graph and coordinates equal the original prepared
seed-566 example. The action tables are numerically enumerated before sampling.
Run this module as a script alongside flow.py and adaptive_network.py.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from flow import start, Pulse, net

OUT = Path(__file__).resolve().parents[1]/'data'
OUT.mkdir(exist_ok=True)
NETWORK, INITIAL = start(566)
STEPS, NPATHS = 4096, 1024
EXPERIMENTS = [(.60,24),(.90,24),(1.20,24),(.90,360)]

def write(name,rows):
    with (OUT/('repeat_'+name+'.csv')).open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

def mask(g):
    return np.packbits(g).tobytes().hex()

def batch(args):
    """Unchanged t=0 state for every outgoing edge from a given graph."""
    g,amp,angles=args
    r=net.equilibrium(NETWORK,g)
    assert r.margin.min()>0
    out=[]
    for angle in angles:
        coarse=Pulse(NETWORK,r,angle,amp=amp,T=4.,h=.025)
        u=Pulse(NETWORK,r,angle,amp=amp,T=4.,h=.0125)
        assert np.array_equal(coarse.g,u.g)
        assert len(coarse.load)==len(u.load)
        assert [q.edge for q in coarse.events]==[q.edge for q in u.events]
        error=max([abs(q.end-v.end) for q,v in zip(coarse.events,u.events)]+[0.])
        assert error<1.e-8
        # Continue the no-switch terminal tail all the way to the resting state.
        # This adds the small remaining quadratic relaxation energy.
        last=u.parts[-1]
        y=last.at(u.end)-u.final.X
        tail=.5*np.sum(y*(net.stiffness(NETWORK,u.g)@y))
        budget=abs(u.final.energy-r.energy+u.Q+tail+u.J-u.W)
        assert budget<1.e-9
        rec=dict(angle=angle,S=len(u.events),D=u.D,S_load=len(u.load)-1,
                 S_release=len(u.after)-1,work=u.W,loss_flow=u.Q+tail,
                 loss_switch=u.J,balance_error=budget,dt_error=error)
        out.append((u.g,rec))
    return out

def enumerate_graph(amp,menu,pool):
    """Breadth-first enumeration in angle order, including self-loops."""
    graphs=[INITIAL.g]
    idx={mask(INITIAL.g):0}
    actions=[]
    first=0
    while first<len(graphs):
        stop=len(graphs)
        assert stop<1000, 'Unexpected state count. Check ensemble and parameters.'
        chunk=15 if menu>24 else 6
        jobs=[(graphs[i],amp,[k*360./menu for k in range(j,min(j+chunk,menu))])
              for i in range(first,stop) for j in range(0,menu,chunk)]
        records=[row for rows in pool.map(batch,jobs) for row in rows]
        for number,(g,record) in enumerate(records):
            key=mask(g)
            if key not in idx:
                idx[key]=len(graphs);graphs.append(g)
            actions.append(dict(amp=amp,menu=menu,source=first+number//menu,
                                target=idx[key],**record))
        first=stop
        print('amp',amp,'menu',menu,'processed',first,'known',len(graphs),flush=True)
    assert len(actions)==len(graphs)*menu
    return graphs,actions


def kernel_stats(amp,menu,graphs,actions):
    """Solve finite-menu absorption, residence and stationary reward equations."""
    par=dict(amp=amp,menu=menu)
    n=len(graphs)
    def matrix(key):return np.array([r[key] for r in actions]).reshape(n,menu)
    dest,S,D=map(matrix,('target','S','D'))
    eflow,ejump,W=map(matrix,('loss_flow','loss_switch','work'))
    C=np.stack([np.bincount(row,minlength=n) for row in dest])
    P=C/menu
    assert np.all(C.sum(axis=1)==menu)
    edge_rows=[]
    for i,j in np.argwhere(C):
        m=dest[i]==j
        edge_rows.append(dict(**par,source=i,target=j,count=C[i,j],prob=P[i,j],
                              total_S=S[i,m].sum(),total_D=D[i,m].sum()))
    ncomp,comp=connected_components(C,directed=True,connection='strong')
    # Label components deterministically by the smallest BFS state index.
    groups=sorted([np.flatnonzero(comp==k) for k in range(ncomp)],key=lambda g:g.min())
    closed=np.zeros(n,dtype=bool)
    classes=[]
    for k,g in enumerate(groups):
        comp[g]=k
        if C[g][:,g].sum()==menu*len(g):
            closed[g]=True
            classes.append(g)
    transient=np.flatnonzero(~closed)
    # F[t,i] is the expected number of visits to transient state i from t,
    # counting the starting state. All chains here start at state 0.
    assert len(transient)>0 and transient[0]==0
    F=np.linalg.solve(np.eye(len(transient))-P[transient][:,transient],
                      np.eye(len(transient)))
    prob_entry=F[0]@P[transient]
    tau=F[0].sum()
    stationary=np.zeros(n)
    class_rows=[]
    for g in classes:
        # At least one self-loop per terminal SCC implies aperiodicity.
        assert np.any(C[g,g]>0)
        mu=prob_entry[g].sum()
        A=P[g][:,g].T-np.eye(len(g));A[-1]=1.
        w=np.linalg.solve(A,np.eye(len(g))[:,-1])
        assert mu>0 and np.all(w>0)
        stationary[g]=mu*w
        def mean(q):return w@q[g].mean(axis=1)
        assert abs(mean(W)-mean(eflow)-mean(ejump))<1e-9
        class_rows.append(dict(**par,scc=comp[g[0]],size=len(g),states=' '.join(map(str,g)),
                         absorption_prob=mu,class_mean_S=mean(S),class_mean_D=mean(D),
                         prob_active=mean(S>0),prob_changed=mean(D>0),
                         mean_work=mean(W),mean_flow_loss=mean(eflow),mean_switch_loss=mean(ejump)))
    assert abs(stationary.sum()-1)<1e-10 and abs(stationary@P-stationary).max()<1e-10
    r=[net.equilibrium(NETWORK,g) for g in graphs]
    rho=np.array([net.stability_radius(NETWORK,x) for x in r])
    E=np.array([x.energy for x in r])
    assert np.max(abs(E[dest]-E[:,None]+eflow+ejump-W))<1.e-9
    frozen=closed&(S.max(axis=1)==0)
    sample=simulate(par,dest,S,D,rho,closed,P)
    state_rows=[]
    for i,g in enumerate(graphs):
        state_rows.append(dict(**par,state=i,mask=mask(g),scc=comp[i],closed=int(closed[i]),
                          frozen=int(frozen[i]),rho=rho[i],first_step_prob=P[0,i],
                          limit_prob=stationary[i],mean_S=S[i].mean(),mean_D=D[i].mean(),
                          energy=E[i],bonds=int(g.sum()),active_angles=int((S[i]>0).sum()),
                          changed_angles=int((D[i]>0).sum()),positive_time=int(C[:,i].sum()>0)))
    cdf=[]
    for label,probs in [('initial',np.eye(n)[0]),('first',P[0]),('limit',stationary)]:
        total=0.
        for i in np.argsort(rho):
            if probs[i]>0:
                total+=probs[i]
                cdf.append(dict(**par,stage=label,state=i,rho=rho[i],mass=probs[i],cdf=total))
    Z=stationary@S.mean(axis=1)
    summary=dict(**par,n_reachable=n,n_scc=ncomp,n_closed=len(classes),
                 frozen_classes=int(frozen.sum()),closed_sizes=' '.join(str(len(g)) for g in classes),
                 prob_frozen=stationary[frozen].sum(),E_tau=tau,asymptotic_S=Z,
                 asymptotic_D=stationary@D.mean(axis=1),
                 asymptotic_change_prob=stationary@(D>0).mean(axis=1),
                 first_S=S[0].mean(),first_D=D[0].mean(),n_first=(C[0]>0).sum(),
                 mean_rho_initial=rho[0],mean_rho_first=P[0]@rho,mean_rho_limit=stationary@rho,
                 rho_min_reachable=rho.min(),rho_min_limit=rho[closed].min(),rho_max_limit=rho[closed].max(),
                 max_budget_error=max(q['balance_error'] for q in actions),
                 max_time_error=max(q['dt_error'] for q in actions),
                 asymptotic_work=stationary@W.mean(axis=1),asymptotic_Q=stationary@eflow.mean(axis=1),
                 asymptotic_J=stationary@ejump.mean(axis=1),n_steps=STEPS,n_paths=NPATHS,
                 seed=seed_for(amp,menu))
    print(summary,flush=True)
    return dict(summary=[summary],edges=edge_rows,actions=actions,states=state_rows,
                classes=class_rows,cdf=cdf,**sample)

def seed_for(amp,menu):
    return 566000+1000*round(100*amp)+menu

def simulate(par,dest,S,D,rho,closed,P):
    """Independent draws from a finite angle set with replacement.
    Each experiment resets only at path start. Endpoints are equilibrium states.
    Track changed transitions returning to an already visited graph, excluding
    both inactive self-loops and any transient-only excursion inside a pulse.
    """
    m=par['menu'];n=len(rho)
    rng=np.random.default_rng(seed_for(par['amp'],m))
    row=np.arange(NPATHS)
    idx=np.zeros(NPATHS,dtype=np.int32)
    seen=np.zeros((NPATHS,n),bool);seen[:,0]=True
    first_closed=np.zeros(NPATHS,dtype=np.int32)
    returned=np.zeros(NPATHS,dtype=np.int32)
    total_S=np.zeros(NPATHS,dtype=np.int64)
    total_D=total_S.copy()
    law=np.zeros(n);law[0]=1.
    exS,exD=S.mean(axis=1),D.mean(axis=1)
    blocks=[];history=[]
    # Windows of length 1,2,4,...,2048 and a final one-step endpoint.
    for low in (2**j for j in range(STEPS.bit_length())):
        high=min(2*low-1,STEPS)
        obsS=np.zeros(NPATHS);obsD=np.zeros(NPATHS)
        symS=symD=0.;cnt_return=0
        for k in range(low,high+1):
            j=rng.integers(m,size=NPATHS)
            s,d=S[idx,j],D[idx,j]
            nxt=dest[idx,j];ret=(nxt!=idx)&seen[row,nxt]
            seen[row,nxt]=True
            returned+=ret;cnt_return+=ret.sum()
            first_closed[(first_closed==0)&closed[nxt]]=k
            total_S+=s;total_D+=d;obsS+=s;obsD+=d
            history.append(dict(**par,k=k,source=idx[0],angle=j[0]*360./m,target=nxt[0],
                                S=s[0],D=d[0],distinct=seen[0].sum(),rho=rho[nxt[0]],
                                nontrivial_return=int(ret[0])))
            symS+=law@exS;symD+=law@exD
            law=law@P
            idx=nxt
        length=high-low+1
        q10,q50,q90=np.quantile(rho[idx],[.1,.5,.9])
        blocks.append(dict(**par,lo=low,hi=high,mean_S=obsS.mean()/length,mean_D=obsD.mean()/length,
                     se_S=obsS.std(ddof=1)/np.sqrt(NPATHS)/length,
                     distinct=seen.sum(axis=1).mean(),rho_q10=q10,rho_med=q50,rho_q90=q90,
                     prob_closed=closed[idx].mean(),return_rate=cnt_return/(NPATHS*length),
                     prob_ever_returned=(returned>0).mean(),
                     expected_S=symS/length,expected_D=symD/length,
                     expected_rho=law@rho,expected_prob_closed=law@closed,
                     rho_mean=rho[idx].mean()))
    paths=[dict(**par,path=k,terminal=idx[k],distinct=seen[k].sum(),S=total_S[k],
                D=total_D[k],nontrivial_returns=returned[k],first_closed=first_closed[k],
                terminal_rho=rho[idx[k]]) for k in row]
    return dict(blocks=blocks,example=history,paths=paths)

def main():
    tables={}
    with ProcessPoolExecutor(max_workers=int(os.environ.get('KN_WORKERS','4'))) as pool:
        for amp,menu in EXPERIMENTS:
            graphs,actions=enumerate_graph(amp,menu,pool)
            for key,rows in kernel_stats(amp,menu,graphs,actions).items():
                tables.setdefault(key,[]).extend(rows)
    for key,rows in tables.items():write(key,rows)

if __name__=='__main__':main()
