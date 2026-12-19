"""Build a self-contained offline viewer for the mixed-network pulse experiment.
Run python code/build_explorer.py from the desired output directory. Each
distinct graph contributes one spectral decomposition. The browser evaluates
the continuous solution from these modes and the precomputed event records.
"""
import json
from pathlib import Path
from flow import Pulse, start, net
import numpy as np

def data():
    p,r = start(566,6,5)
    graphs = {}
    def graph(part):
        key = part.g.tobytes()
        if key not in graphs:
            graphs[key] = dict(id=len(graphs),
                mask=part.g.astype(int).tolist(), eigen=part.E.tolist(),
                vectors=part.V.T.tolist())
        return graphs[key]['id']
    holds = {}
    xmax=0.
    last=0.
    for T in (4.,1.65):
        sims=[]
        for a in range(360):
            run = Pulse(p,r,a,amp=.9,T=T,h=.0125)
            parts = [[b.t, graph(b), b.edge] for b in run.parts]
            # Independent reference data for the client-side propagator.
            end = run.final.X
            last=max(last,parts[-1][0])
            xmax=max(xmax,np.linalg.norm(run.at(10)[0]-end))
            sims.append(dict(parts=parts, force=run.f.tolist(), D=run.D,
                        largest=max(net.components(p,run.g)),final=end.round(10).tolist()))
        holds[str(float(T)).rstrip('0').rstrip('.')]=sims
        print('T',T,'masks',len({s['parts'][-1][1] for s in sims}),'graphs',len(graphs), 'last event',last,'max error at t=10',xmax)
        print('Examples',[(a,sims[a]['D'],len(sims[a]['parts'])-2,sims[a]['largest']) for a in [345,346,0,60]])
    assert last<10
    return dict(holds=holds, modes=list(graphs.values()), anchors=p.A.tolist(),
             K=p.K.tolist(), x0=r.X.tolist(), driver=p.ind,
             edges=np.array([p.i,p.j,p.k]).T.tolist(), initial=r.g.astype(int).tolist())

def main():
    path=Path(__file__).resolve().with_name('explorer_template.html')
    raw=json.dumps(data(),separators=(',',':'),allow_nan=False)
    assert path.read_text(encoding='utf8').count('__FLOW_DATA__')==1
    Path('KN_I_Explorer.html').write_text(path.read_text(encoding='utf8').replace('__FLOW_DATA__',raw),encoding='utf8')

if __name__=='__main__':main()
