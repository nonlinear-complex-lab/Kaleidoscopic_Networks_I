"""Verify the sensitivity interval by reweighting accepted control draws."""
from pathlib import Path
from decimal import Decimal as D, ROUND_FLOOR, ROUND_CEILING, localcontext
import csv

def check(root):
    def table(name):
        with (root/'data'/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    controls=table('null_by_network')
    trials=table('ens_summary')
    caps={D(r['p']): r for r in table('null_contrasts') if r['scope']=='menu'}
    assert set(caps)=={D('0.6'),D('0.9'),D('1.2')}
    with localcontext() as ctx:
        ctx.prec=40
        for p in sorted(caps):
            rows=[r for r in controls if D(r['p'])==p]
            mass=sum(D(r['weight']) for r in rows)
            unresolved=sum(D(r['unknown']) for r in trials if D(r['amp'])==p)
            diff=sum(D(r['weight'])*(D(r['new_menu'])-D(r['redraw_menu'])) for r in rows)
            lower=(diff-unresolved)/(mass+unresolved)
            upper=(diff+unresolved)/(mass+unresolved)
            for k,v in [('delta',diff/mass),('cap_lo',lower),('cap_hi',upper)]:
                assert abs(v-D(caps[p][k]))<D('1e-12')
            if unresolved==0:
                assert lower==upper
                print(f'p = {p:.2f}, no unresolved mass, point estimate {100*lower:.6f} pp')
            else:
                lo=(100*lower).quantize(D('0.1'),rounding=ROUND_FLOOR)
                hi=(100*upper).quantize(D('0.1'),rounding=ROUND_CEILING)
                print(f'p = {p:.2f}, [{100*lower:.6f}, {100*upper:.6f}] pp, outward [{lo}, {hi}]')
                if p==D('1.2'):
                    assert (lo,hi)==(D('-20.6'),D('21.8'))

if __name__=='__main__':
    check(Path.cwd())
