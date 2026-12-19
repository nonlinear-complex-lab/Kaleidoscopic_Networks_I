"""Independent continuous-time check for single rectangular pulses.

    python audit_flow.py 566 6 5 0 0.90 3 --refine

The six arguments are seed, nx, ny, angle in degrees, nonnegative amplitude,
and duration. Time starts at load application. A fixed 28-unit observation
interval follows release by default. Candidate indices are zero-based.
All displayed site labels are one-based. The graph generator and preparation
rule are shared with adaptive_network.py. The ODE, event locator, and work
balance are independent of any spectral or matrix-exponential solver.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

# Use the local copy of the generator when both files are installed together.
_here = Path(__file__).resolve().parent
for _candidate in (_here, _here.parent / 'code', _here.parent / 'paper1' / 'code'):
    if (_candidate / 'adaptive_network.py').is_file():
        sys.path.insert(0, str(_candidate))
        break
import adaptive_network as net


def mask(g):
    return np.packbits(g).tobytes().hex()


def energy(p, x, g):
    """Internal energy U, with no force term."""
    d = x[p.i] - x[p.j]
    anchor = (p.K[:, None] * (x - p.A)**2).sum() / 2
    gains = p.k * (p.off**2 + p.on**2) / 4
    return float(anchor + (p.k * (d*d).sum(1)/2 - gains)[g].sum())


def audit(seed=566, nx=6, ny=5, angle=0., amplitude=.9, duration=3.,
          max_step=.04, tail=28.):
    """Return a JSON-serializable audit for isolated, transverse crossings.

    Approximate equalities with other crossings or the release time cause an
    explicit error instead of an arbitrary tie break. Reducing max_step checks
    sensitivity to short excursions that a numerical time mesh might miss.
    """
    if min(nx, ny, max_step, duration, tail) <= 0 or amplitude < 0 or nx*ny < 2:
        raise ValueError('Use a positive duration, step size, and tail, and at least two sites')
    p = net.build(seed, nx, ny)
    start, _ = net.relax(p, p.g0)
    g = start.g.copy()
    x = start.X.copy()
    u0 = energy(p, x, g)
    times = []
    # The last unknown integrates the squared speed by the same RK scheme.
    state = np.r_[x.ravel(), 0.]
    split = float(duration)
    force = amplitude * net.direction(angle)
    t = work = jumps = 0.
    max_defect = 0.
    for stage, end in [('load', split), ('release', split + tail)]:
        while t < end:
            rhs = p.K[:, None] * p.A
            if stage == 'load':
                rhs[p.ind] += force
            inc = p.inc[g]
            hess = np.diag(p.K) + inc.T @ (p.k[g, None] * inc)
            radii = np.where(g, p.off, p.on)
            sign = np.where(g, -1., 1.)

            def ode(time, z):
                v = rhs - hess @ z[:-1].reshape(-1, 2)
                out = np.empty_like(z)
                out[:-1] = v.ravel()
                out[-1] = v.ravel() @ v.ravel()
                return out

            def gaps(z):
                a = z[:-1].reshape(-1, 2)
                d = a[p.i] - a[p.j]
                return sign * ((d*d).sum(1) - radii**2)

            def crossing(time, z):
                return gaps(z).min()

            crossing.direction = -1.
            crossing.terminal = True
            if crossing(t, state) <= 0:
                raise ArithmeticError('Initial configuration is on or beyond a switching surface')
            sol = solve_ivp(ode, (t, end), state, method='DOP853', events=crossing,
                            max_step=max_step, atol=2e-14, rtol=2e-12)
            if not sol.success:
                raise ArithmeticError(sol.message)
            t = float(sol.t[-1])
            state = sol.y[:, -1].copy()
            x = state[:-1].reshape(-1, 2)
            if stage == 'load':
                work = float(force @ (x[p.ind] - start.X[p.ind]))
            if sol.status == 1:
                vals = gaps(state)
                e = int(np.argmin(vals))
                if abs(t-split) < 1e-10 or np.count_nonzero(vals <= 1e-10) != 1:
                    raise ArithmeticError('Ambiguous crossing at a load discontinuity or another event')
                v = (rhs - hess @ x)
                i, j = p.i[e], p.j[e]
                slope = 2 * sign[e] * ((x[i] - x[j]) @ (v[i] - v[j]))
                if slope >= -1.e-10:
                    raise ArithmeticError('Non-transverse boundary contact')
                old_u = energy(p, x, g)
                g[e] = ~g[e]
                cost = float(p.k[e] * (p.off[e]**2 - p.on[e]**2) / 4)
                jumps += cost
                if abs(old_u - energy(p, x, g) - cost) > 2e-10:
                    raise ArithmeticError('Switch energy balance failed')
                times.append(dict(time=t, stage=stage, index=e, edge=p.label(e),
                                  kind='form' if g[e] else 'break',
                                  signed_gap_slope=float(slope), jump=cost))
            residual = energy(p, x, g) - u0 + state[-1] + jumps - work
            max_defect = max(max_defect, abs(float(residual)))

    if max_defect > 5e-9 * (1 + abs(work)):
        raise ArithmeticError('Work budget failed')
    # Once released and close to the current equilibrium, every future edge
    # displacement increment from that equilibrium is bounded by sqrt(2)*r,
    # where r is the current Frobenius error. A strict gap gives a tail check.
    stationary = net.equilibrium(p, g).X
    r = float(np.linalg.norm(x-stationary))
    d = np.linalg.norm(stationary[p.i] - stationary[p.j], axis=1)
    gap = float(np.where(g, p.off - d, d - p.on).min())
    return dict(seed=seed, nx=nx, ny=ny, angle=angle, amplitude=amplitude,
                duration=duration, stop_time=t, max_step=max_step,
                driven=int(p.ind)+1, initial_mask=mask(start.g), final_mask=mask(g),
                final_edges=[p.label(e) for e in np.flatnonzero(g)],
                S=len(times), S_load=sum(a['stage']=='load' for a in times),
                S_release=sum(a['stage']=='release' for a in times),
                D=int((start.g ^ g).sum()), events=times, work=work,
                flow_loss=float(state[-1]), jump_loss=jumps, max_budget_error=max_defect,
                residual_to_equilibrium=r, min_terminal_gap=gap,
                tail_certified=bool(gap > np.sqrt(2)*r + 1e-11),
                terminal_position=x.tolist(), equilibrium=stationary.tolist())


def compare(coarse, fine):
    for key in ('final_mask', 'S', 'D', 'S_load', 'S_release'):
        if coarse[key] != fine[key]:
            raise ArithmeticError('Step-size discrepancy in ' + key)
    errors = []
    for a, b in zip(coarse['events'], fine['events']):
        for key in ('index', 'kind', 'stage'):
            if a[key] != b[key]:
                raise ArithmeticError('Step-size discrepancy in ' + key)
        errors.append(abs(a['time'] - b['time']))
    return max(errors, default=0.)


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    for key in ['seed', 'nx', 'ny']:
        arg.add_argument(key, type=int)
    for key in ['angle', 'amplitude', 'duration']:
        arg.add_argument(key, type=float)
    arg.add_argument('--max-step', type=float, default=.04)
    arg.add_argument('--tail', type=float, default=28.)
    arg.add_argument('--refine', action='store_true')
    kw = vars(arg.parse_args())
    refine = kw.pop('refine')
    run = audit(**kw)
    if refine:
        kw['max_step'] *= .5
        finer = audit(**kw)
        run['max_time_error_under_halving'] = compare(run, finer)
    print(json.dumps(run, indent=2, allow_nan=False))
