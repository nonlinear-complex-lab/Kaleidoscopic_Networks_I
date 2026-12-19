"""Check the 3D pulse examples by independently integrating the moving vertices.

Run from the replication root with "python code/check3d.py". Each row of
data/three_checks.csv is one pulse. Event words and times are ordered, with
one-based labels, + for attachment, - for rupture and spaces between events.
The adaptive integration shares only the network data and the preparation
rule with the spectral calculation. It has no prescribed switching times.
"""
import argparse
import csv
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from scipy.integrate import solve_ivp

import adaptive_network as net


ANGLES = [(0, 45), (0, -45), (0, 30), (0, -30), (345, 0), (346, 0)]


def lifted(seed=566):
    p = net.build(seed, 6, 5)
    z = .30 * np.sin(np.arange(1., len(p.K) + 1.))
    return p._replace(A=np.column_stack([p.A, z]))


def cubic(seed=566):
    """Open, unit-spaced, six-neighbor cubic lattice before jitter."""
    coords = np.indices((3, 3, 3)).reshape(3, -1).T.astype(float) - 1.
    n = len(coords)
    ind = int(np.argmin((coords**2).sum(1)))
    d2 = ((coords[:, None] - coords[None, :])**2).sum(2)
    i, j = np.where(np.triu(d2 == 1, 1))
    m = len(i)
    assert m == 54 and ind == 13
    rng = np.random.default_rng(seed)
    coords += rng.uniform(-.095, .095, coords.shape)
    anchors = rng.uniform(.6, 1.4, n)
    k = rng.uniform(.25, .80, m)
    on = rng.uniform(.55, .95, m)
    off = on + rng.uniform(.05, .21, m)
    g0 = rng.random(m) < .52
    return net.Network(coords, ind, i, j, anchors, k, on, off,
                       np.eye(n)[i] - np.eye(n)[j], g0)


def mask(g):
    return np.packbits(g).tobytes().hex()


def internal_energy(p, x, g):
    edges = x[p.i] - x[p.j]
    energy = np.sum(p.K[:, None] * (x - p.A)**2) / 2
    strain = p.k * np.sum(edges**2, axis=1) / 2
    gains = p.k * (p.off**2 + p.on**2) / 4
    return float(energy + np.sum((strain - gains)[g]))


def audit(p, initial, azimuth, elevation, max_step, magnitude=.90, hold=4.):
    """DOP853, over 28 post-release time units, switching at gap exits."""
    az, el = np.deg2rad([azimuth, elevation])
    force = magnitude * np.array([np.cos(el) * np.cos(az),
                                  np.cos(el) * np.sin(az), np.sin(el)])
    g = initial.g.copy()
    x = initial.X.copy()
    y = np.r_[x.ravel(), 0.]  # last component accumulates integral of speed squared
    e0 = internal_energy(p, x, g)
    t = jump_loss = work = defect = 0.
    records = []
    for load, stop in ((True, hold), (False, hold + 28.)):
        while t < stop:
            coeff = p.k[g, None]
            incidence = p.inc[g]
            intercept = p.K[:, None] * p.A
            if load:
                intercept[p.ind] += force
            H = np.diag(p.K) + incidence.T @ (coeff * incidence)
            radii = np.where(g, p.off, p.on)
            sign = np.where(g, -1., 1.)

            def rhs(_, z):
                v = (intercept - H @ z[:-1].reshape(-1, 3)).ravel()
                w = np.empty_like(z)
                w[:-1] = v
                w[-1] = v @ v
                return w

            def signed_sq_gap(z):
                X = z[:-1].reshape(-1, 3)
                d = X[p.i] - X[p.j]
                return sign * ((d*d).sum(1) - radii**2)

            def first_exit(_, z):
                return signed_sq_gap(z).min()

            first_exit.terminal = True
            first_exit.direction = -1
            if first_exit(t, y) <= 0:
                raise ArithmeticError('A phase starts outside its strict domain')
            sol = solve_ivp(rhs, (t, stop), y, events=first_exit, method='DOP853',
                            rtol=2.e-12, atol=2.e-14, max_step=max_step)
            if not sol.success:
                raise ArithmeticError(sol.message)
            t = float(sol.t[-1])
            y = sol.y[:, -1].copy()
            x = y[:-1].reshape(-1, 3)
            if load:
                work = float(force @ (x[p.ind] - initial.X[p.ind]))
            if sol.status == 1:
                gaps = signed_sq_gap(y)
                e = int(np.argmin(gaps))
                if (abs(t-hold) < 1.e-10 or abs(gaps[e]) > 1.e-10
                        or np.count_nonzero(gaps <= 1.e-10) != 1):
                    raise ArithmeticError('Unresolved contact or coincidence with release')
                i, j = p.i[e], p.j[e]
                v = intercept - H @ x
                slope = 2 * sign[e] * ((x[i] - x[j]) @ (v[i] - v[j]))
                if slope >= -1.e-10:
                    raise ArithmeticError('Unresolved grazing contact')
                before = internal_energy(p, x, g)
                g[e] = ~g[e]
                cost = p.k[e] * (p.off[e]**2 - p.on[e]**2) / 4
                if abs(before - internal_energy(p, x, g) - cost) > 2.e-10:
                    raise ArithmeticError('Energy jump mismatch')
                jump_loss += cost
                records.append((t, ('+' if g[e] else '-') + p.label(e)))
            err = internal_energy(p, x, g) - e0 + y[-1] + jump_loss - work
            defect = max(defect, abs(float(err)))

    # Bound all future edge displacements by contraction after the final time.
    xeq = np.linalg.solve(H, p.K[:, None] * p.A)
    err_x = np.linalg.norm(x - xeq)
    d = np.linalg.norm(xeq[p.i] - xeq[p.j], axis=1)
    slack = np.min(np.where(g, p.off-d, d-p.on)) - np.sqrt(2.) * err_x
    if slack <= 1.e-11 or defect > 5.e-9:
        raise ArithmeticError('Tail or work check failed')
    return dict(site=int(p.ind)+1, azimuth=azimuth, elevation=elevation,
                magnitude=magnitude, hold=hold,
                initial_mask=mask(initial.g), final_mask=mask(g),
                edges_in=int(initial.g.sum()), edges_out=int(g.sum()),
                largest_in=max(net.components(p, initial.g)),
                largest_out=max(net.components(p, g)),
                lost=int((initial.g & ~g).sum()), formed=int((~initial.g & g).sum()),
                D=int((initial.g ^ g).sum()), S=len(records),
                S_release=sum(t0 > hold for t0, _ in records),
                word=' '.join(word for _, word in records),
                times=[t0 for t0, _ in records], stop_time=t,
                energy_in=e0, energy_out=internal_energy(p, x, g), work=work,
                flow_loss=float(y[-1]), jump_loss=float(jump_loss),
                budget_error=defect, tail_slack=float(slack))


def two_steps(p, initial, azimuth, elevation):
    lo = audit(p, initial, azimuth, elevation, .04)
    hi = audit(p, initial, azimuth, elevation, .02)
    for k in ('word', 'final_mask', 'S_release', 'D'):
        if lo[k] != hi[k]:
            raise ArithmeticError('Disagreement in ' + k)
    hi['max_step'] = .02
    hi['coarse_max_step'] = .04
    hi['max_time_difference'] = max(
        (abs(u-v) for u, v in zip(lo['times'], hi['times'])), default=0.)
    if hi['max_time_difference'] > 1.e-8:
        raise ArithmeticError('Disagreement in event times')
    hi['times'] = ' '.join(format(t, '.16g') for t in hi['times'])
    return hi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('data/three_checks.csv'))
    args = ap.parse_args()
    rows = []
    for kind, constructor in [('lifted', lifted), ('cube', cubic)]:
        seed = 566
        p = constructor(seed)
        state, _ = net.relax(p, p.g0, np.zeros(3))
        if np.linalg.matrix_rank(state.X - state.X.mean(0)) != 3:
            raise ArithmeticError('The prepared sites lie in a plane')
        for az, el in ANGLES:
            m = two_steps(p, state, az, el)
            rows.append(dict(family=kind, seed=seed, **m))
            print(kind, az, el, m['lost'], m['formed'], m['largest_out'],
                  m['S_release'], m['max_time_difference'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print('Total events', sum(row['S'] for row in rows))
    print('Maximum balance defect', max(row['budget_error'] for row in rows))
    print('Minimum tail slack', min(row['tail_slack'] for row in rows))


if __name__ == '__main__':
    main()
