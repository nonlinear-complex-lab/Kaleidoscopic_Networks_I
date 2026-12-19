"""Paired continuous vs equilibrium tests, plus the 360-direction case study."""
import os, csv
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from flow import start, Pulse, net
from mixed import make_graph,FAMILIES,SIZES,vec_mask
from paired import save

def case(p,r,a,t):
    s=Pulse(p,r,a,T=t,h=.025)
    z=Pulse(p,r,a,T=t,h=.0125)
    assert [v.edge for v in s.events]==[v.edge for v in z.events] and np.array_equal(s.g,z.g)
    err=max([abs(q.end-u.end) for q,u in zip(z.events,s.events)]+[0.])
    eq,held,up,dn=net.pulse(p,r,a)
    row=dict(angle=a,T=t,S_on=len(z.load)-1,S_off=len(z.after)-1,D=z.D,
             first=z.events[0].end if z.events else np.inf,n_edges=int(z.g.sum()),
             largest=max(net.components(p,z.g)),end_mask=vec_mask(z.g),
             eq_mask=vec_mask(eq.g),eq_D=int((r.g^eq.g).sum()),different=int((eq.g!=z.g).any()),
             work=z.W,viscous=z.Q,switch_loss=z.J,balance_error=z.error,bracket_error=err)
    return z,row
def group(args):
    b,j,i=args
    seed=b*10000+1000*j+i
    p=make_graph(FAMILIES[j],*SIZES[b],seed)
    r=net.relax(p,p.g0)[0]
    rows=[]
    for theta in range(0,360,15):
        s,row=case(p,r,theta,4.)
        rows.append(dict(N=len(p.K),family=FAMILIES[j],seed=seed,**row))
    return rows
def star(t):
    p,r=start()
    rows=[];ev=[]
    for a in range(360):
        s,row=case(p,r,a,t)
        rows.append(row)
        for q in s.events:
            e=q.edge
            ev.append(dict(T=t,angle=a,time=q.end,edge=p.label(e),action='break' if q.g[e] else 'form',
                           speed_pre=np.linalg.norm(q.v(q.end)),speed_post=np.linalg.norm(s.segment(q.end).v(q.end))))
    return rows,ev
def words():
    p,r=start()
    rows=[]
    for a in (0,60,180,345,346):
        for b in (0,60,180,345,346):
            s=Pulse(p,r,a,T=4,h=.0125)
            z=Pulse(p,s.final,b,T=4,h=.0125)
            rows.append(dict(first=a,second=b,mask1=vec_mask(s.g),mask2=vec_mask(z.g),
                         D1=s.D,D2=z.D,end_distance=int((z.g^r.g).sum()),switches=len(s.events)+len(z.events)))
    save('flow_pairs',rows)
if __name__=='__main__':
    workers=int(os.getenv('KN_WORKERS','4'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        v,w=zip(*list(pool.map(star,[1.65,4.])))
        save('flow_angular',sum(v,[]));save('flow_events',sum(w,[]))
        words()
        for rows in v:
            print('run',rows[0]['T'], 'count',len(set(r['end_mask'] for r in rows)),'error',max(r['bracket_error'] for r in rows),flush=True)
        groups=[(b,j,i) for b in range(2) for j in range(3) for i in range(50)]
        res=list(pool.map(group,groups))
        rows=sum(res,[])
        save('flow_ensemble',rows)
        print(len(rows),max(r['bracket_error'] for r in rows),max(r['balance_error'] for r in rows))
        print('n, family, active, post-release, mismatch, >1 ends per graph, median masks, max masks')
        for i in range(6):
            sets=res[i*50:(i+1)*50]
            u=sum(sets,[])
            m=[len(set(r['end_mask'] for r in sub)) for sub in sets]
            print(u[0]['N'],u[0]['family'],sum(r['S_on']+r['S_off']>0 for r in u),
                  sum(r['S_off']>0 for r in u),sum(r['different'] for r in u),
                  sum(k>1 for k in m),np.median(m),max(m))

