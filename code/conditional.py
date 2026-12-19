"""Subset summaries of the matched fixed-site experiment, including capped searches."""
import csv
from pathlib import Path
from statistics import mean
D=Path(__file__).resolve().parents[1]/'data'
def read(name):
    with (D/(name+'.csv')).open() as f: return list(csv.DictReader(f))
def main():
    index={(int(x['seed']),float(x['amp'])):x for x in read('ens_summary')+read('ens_summary_extra')}
    assert len(index)==7500
    grid=sorted({p for i,p in index})
    ids=sorted({i for i,p in index})
    active=lambda i,p:float(index[i,p]['first_S'])>0
    base=[i for i in ids if active(i,.6)]
    assert len(base)==177
    output=[]
    for p in grid:
        row={'p':p}
        responsive=[i for i in ids if active(i,p)]
        for key,subset in [('all',ids),('react',responsive),('same',base)]:
            q=[index[i,p] for i in subset]
            L=mean(float(t['frozen']) for t in q)
            U=mean(1-float(t['active']) for t in q)
            assert 0<=L<=U+1e-9 and U<=1+1e-9
            row.update({key+'_n':len(q),key+'_lo':L,key+'_hi':max(L,U),
                        key+'_complete':sum(int(t['complete']) for t in q)})
            if key=='react':
                a=row['all_lo']*300-(300-len(subset))
                assert abs(a-len(q)*L)<1e-7
        if p>=.6: assert set(base)<=set(responsive)
        output.append(row)
    with (D/'ens_conditional.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    for r in output:
        if r['p'] in (.6,.9,1.2): print(r)
if __name__=='__main__':main()
