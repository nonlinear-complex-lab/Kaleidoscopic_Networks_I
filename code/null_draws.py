"""Draw untrained occupancies for networks with resolved trained frozen mass.

Parents are those represented in ens_readout.csv with trained=1. For each
parent, draw Bernoulli(.52) occupancies independently, relax at zero, and
compute the 24-direction and all-angle first-switch radii. A short fixed-time
screen can skip a full radius search for masks strictly below all relevant
amplitudes. Skipped radii are left blank, not assigned their screening bound.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k] = '1'
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import numpy as np
from mixed import make_graph, vec_mask
from radius_ensemble import graphs, costs, component, solve, T, net

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data'
MASTER = 9172356
BLOCK = 16
DRAWS = 512


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT/(name+'.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def screen(p, state):
    """Upper bound on the menu radius by testing the gain at release."""
    ids = np.flatnonzero(component(p, state.g))
    if not len(ids):
        return np.inf
    lengths, _ = costs(p, state, ids)
    lam, V = np.linalg.eigh(net.stiffness(p, state.g))
    w = V @ (V[p.ind]*(-np.expm1(-lam*T))/lam)
    gain = np.abs(w[p.i[ids]]-w[p.j[ids]])
    score = np.max(gain/lengths[:, 1])
    return 1/score if score else np.inf


def draw_block(args):
    nx, ny, family, seed, start, pmin = args
    p = make_graph(family, nx, ny, seed)
    rng = np.random.default_rng([MASTER, seed, start])
    out = []
    for i in range(start, start + BLOCK):
        g0 = rng.random(len(p.k)) < .52
        state, _ = net.relax(p, g0)
        assert np.min(state.margin) > 0.
        bound = screen(p, state)
        lower = upper = full = ''
        if bound >= pmin*(1-1.e-7):
            result = solve(p, state)
            lower, upper = result['menu_lower'], result['menu_upper']
            full = result['all_upper']
            assert lower <= bound*(1+1.e-12)
            assert np.isfinite(full)
        out.append(dict(seed=seed, draw=i, mask=vec_mask(state.g),
                        release_upper=bound, menu_lower=lower,
                        menu_upper=upper, all_upper=full))
    return out


def targets():
    levels = defaultdict(set)
    for r in read('ens_readout'):
        if int(r['trained']):
            levels[int(r['seed'])].add(float(r['p']))
    return levels


def generate():
    levels = targets()
    seeds = [(nx, ny, f, s) for nx, ny, f, s in graphs() if s in levels]
    jobs = [(nx, ny, f, s, i, min(levels[s])) for i in range(0, DRAWS, BLOCK)
            for nx, ny, f, s in seeds]
    print(len(seeds), 'parents,', len(jobs)*BLOCK, 'new draws', flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=int(os.environ.get('KN_WORKERS', 2))) as pp:
        with (OUT/'null_draws.csv').open('w', newline='') as file:
            for j, rows in enumerate(pp.map(draw_block, jobs)):
                if j == 0:
                    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                    writer.writeheader()
                writer.writerows(rows)
                if (j+1) % 250 == 0:
                    print(j+1, '/', len(jobs), 'blocks, elapsed',
                          round(time.monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    generate()
