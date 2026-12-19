"""First-switch thresholds for one driven site in the planar ensemble.

The pulse is rectangular, with continuous overdamped motion on the
fixed graph up to the first exit. Both the full unit circle and the
24-direction training menu are antipodally symmetric. The numerical
bounds account for interpolation error in time, without outward rounding.
Run readout.py for the full experiment.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from mixed import make_graph, FAMILIES, SIZES, vec_mask
import adaptive_network as net

OUT = Path(__file__).resolve().parents[1]/'data'
T = 4.
EPS = 1.e-8


def read(name):
    with (OUT/(name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT/(name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def thaw(h, p):
    packed = np.frombuffer(bytes.fromhex(h), dtype='u1')
    return np.unpackbits(packed)[:len(p.i)].astype(bool)


def component(p, g):
    """Only candidates touching the driven component can move."""
    active = np.zeros(len(p.K), bool)
    active[p.ind] = True
    while True:
        touch = active[p.i] | active[p.j]
        u = touch & g & (active[p.i] ^ active[p.j])
        if not np.any(u):
            return touch
        active[p.i[u]] = True
        active[p.j[u]] = True


def costs(p, rest, ids):
    """Shortest displacements to strict exit, by edge and angular scope."""
    d = p.inc[ids] @ rest.X
    L = np.linalg.norm(d, axis=1)
    g = rest.g[ids]
    radius = np.where(g, p.off[ids], p.on[ids])
    delta = np.where(g, radius-L, L-radius)
    assert np.min(delta) > 0
    # Outward ray for rupture, toward the center for formation.
    theta = np.arctan2(d[:, 1], d[:, 0]) + np.pi*(~g)
    phi = np.rint(theta*12/np.pi)*np.pi/12
    u = L*np.cos(theta-phi)
    # Both quadratic roots relevant to first exits rationalize this way.
    # A missing bond that only touches the activation circle does not form.
    det = radius**2 - (L*np.sin(theta-phi))**2
    menu = np.divide(delta*(L+radius), u+np.sqrt(np.maximum(det, 0)),
                     out=np.full_like(delta, np.inf), where=det > 0)
    assert np.all(menu >= delta*(1-1e-12))
    return np.stack([delta, menu], axis=-1), np.stack([theta, phi], axis=-1)


def solve(p, rest):
    """Bound the maxima of |g_e(t)| / cost_e in both angular scopes."""
    ids = np.flatnonzero(component(p, rest.g))
    winners = np.zeros((2, 3))  # global edge, time, angle
    best = np.zeros(2)
    if len(ids):
        lengths, theta = costs(p, rest, ids)
        lam, V = np.linalg.eigh(net.stiffness(p, rest.g))
        W = (p.inc[ids] @ V)*(V[p.ind]/lam)

        def update(e, times, values):
            # Each candidate sample determines a witness direction and time.
            scores = np.abs(values[:, None])/lengths[e]
            for j, k in enumerate(scores.argmax(axis=0)):
                if scores[k, j] > best[j]:
                    best[j] = scores[k, j]
                    angle = (theta[e[k], j] + np.pi*(values[k] < 0)) % (2*np.pi)
                    winners[j] = ids[e[k]], times[k], angle

        def cutoff():
            # An edge interval can be discarded once neither angular scope
            # can improve its sampled global maximum by the tolerance.
            with np.errstate(invalid='ignore'):
                v = lengths*best
            return np.where(np.isfinite(lengths), v, np.inf).min(axis=1)*(1+EPS)

        for phase in range(2):
            # Gain in each phase = W0 + W1 @ exp(-lam * local_time).
            grid = np.linspace(0, T, 17)
            if phase == 0:
                W0, W1 = W.sum(axis=1), -W
            else:
                grid = np.r_[grid, np.arange(4.5, 10.1, .5), np.arange(11, 21),
                             24, 30, 40, 52, 64]
                W0 = np.zeros(len(ids))
                W1 = W*(-np.expm1(-lam*T))
            E = np.exp(-grid[:, None]*lam)
            gains = E @ W1.T + W0
            gains[0, :] = 0 if phase == 0 else W1.sum(axis=1)
            at = np.abs(gains).argmax(axis=0)
            edges = np.arange(len(ids))
            update(edges, grid[at] + phase*T, gains[at, edges])

            # The interpolation error on a cell of length h is bounded by
            # h^2 max|g''| / 8. Bound curvature by absolute modal weights.
            curv = (E[:-1]*lam**2) @ np.abs(W1).T
            left, right = gains[:-1], gains[1:]
            upper = np.maximum(abs(left), abs(right)) + np.diff(grid)[:, None]**2*curv/8
            ind, e = np.where(upper > cutoff())
            lo, hi = grid[ind], grid[ind+1]
            v0, v1 = left[ind, e], right[ind, e]
            iteration = 0
            while len(e):
                iteration += 1
                assert iteration < 35
                mid = (lo+hi)/2
                vm = W0[e] + np.einsum('ij,ij->i', np.exp(-mid[:, None]*lam), W1[e])
                update(e, mid + phase*T, vm)
                # Every retained (edge, cell) produces two child cells.
                e = np.r_[e, e]
                lo, hi = np.r_[lo, mid], np.r_[mid, hi]
                v0, v1 = np.r_[v0, vm], np.r_[vm, v1]
                c = np.einsum('ij,ij->i', np.exp(-lo[:, None]*lam)*lam**2, np.abs(W1[e]))
                up = np.maximum(abs(v0), abs(v1)) + (hi-lo)**2*c/8
                keep = up > cutoff()[e]
                e, lo, hi, v0, v1 = (a[keep] for a in (e, lo, hi, v0, v1))
            if phase == 1:
                # The absolute modal sum decreases for the entire tail.
                assert np.all(np.abs(W1) @ E[-1] <= cutoff())
    row = {}
    for j, m in enumerate(('all', 'menu')):
        high = 1/best[j] if best[j] > 0 else np.inf
        k, t, s = winners[j]
        row.update({m+'_lower': high/(1+EPS), m+'_upper': high,
                    m+'_edge': p.label(int(k)) if best[j] else '',
                    m+'_time': t if best[j] else '',
                    m+'_angle': np.rad2deg(s) if best[j] else ''})
    return row


def graphs():
    for b, (nx, ny) in enumerate(SIZES):
        for j, family in enumerate(FAMILIES):
            for s in range(50):
                yield nx, ny, family, b*10000 + j*1000 + s


def job(spec):
    nx, ny, family, seed, masks = spec
    p = make_graph(family, nx, ny, seed)
    initial = vec_mask(net.relax(p, p.g0)[0].g)
    out = []
    for h in sorted(set(masks + [initial])):
        state = net.equilibrium(p, thaw(h, p))
        out.append(dict(N=nx*ny, family=family, seed=seed, site=p.ind+1,
                        mask=h, prepared=int(h == initial), **solve(p, state)))
    return out


def run():
    masks = {seed: [] for nx, ny, f, seed in graphs()}
    for r in read('ens_frozen'):
        masks[int(r['seed'])].append(r['mask'])
    jobs = [(nx, ny, f, seed, masks[seed]) for nx, ny, f, seed in graphs()]
    with ProcessPoolExecutor(max_workers=min(2, int(os.environ.get('KN_WORKERS', 2)))) as pp:
        data = sum(pp.map(job, jobs), [])
    save('ens_radii', data)
    return data


if __name__ == '__main__':
    run()
