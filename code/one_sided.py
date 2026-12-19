"""Check one-sided and alternating stars on the full fixed-mask matrices.

Run python code/one_sided.py. The event search uses physical time t and
coordinates Y = n (X - reference) / epsilon. Energies are divided by epsilon^2.
The modal range checks use floating point, without directed rounding.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq


def experiment(N, T, alternating=False, eps=1.e-7, trace=None):
    """One full negative -> positive -> negative cycle with repeated commands and unloaded rests."""
    n = max(1., N**(2/3) / T)
    tau = (n*T - np.log(2.))/N
    a = np.tanh(tau/2)
    assert 0 < a < 1
    k = eps*a
    sign = np.ones(N)
    if alternating:
        sign[1::2] = -1.
    neg_count = int((sign < 0).sum())
    c = (np.arange(N) + .5 - neg_count)*a
    # Gap length = 1 - (epsilon/n) sign_j (Y_0 - Y_j).
    # A positive command crosses c_j + 1/2, a negative one c_j - 1/2.
    # Each crossing activates positive or negative leaves, respectively,
    # when the leaf sign matches the command, otherwise it deactivates.
    assert np.all(1. - eps/n*(sign*c + .5) > 0)
    h = (a/(2*n))*(1. - eps/n*sign*c)
    anchors = np.r_[n, np.full(N, 1./eps)]
    mask = sign < 0

    def fixed(command):
        H = np.diag(anchors)
        H[0,0] += mask.sum()*k
        H[0,1:] = H[1:,0] = -k*mask
        H[1:,1:] += np.diag(k*mask)
        rhs = n*np.r_[command + a*sign[mask].sum(), -a*sign*mask]
        return H, np.linalg.solve(H, rhs)

    def distance(Y):
        return Y[0] - Y[1:]

    def margin(Y):
        return .5 + np.where(mask, 1., -1.)*sign*(distance(Y) - c)

    def energy(Y):
        d = distance(Y)
        return (anchors @ (Y**2)/(2*n*n)
                + (a/n*sign*(c-d) + k/(2*n*n)*(d*d - c*c - .25))[mask].sum())

    def check_interval(g, G, lam, left, right, crossing, depth=0):
        """Check margins g+G*exp(-lam*t) until the root or the segment end.

        Bound each modal term separately. For the crossing candidate, a
        strictly negative derivative on the interval suffices instead of
        a positive lower bound. At infinity the exponential is exactly zero.
        """
        lo = G * np.exp(-lam*left)
        hi = G * np.exp(-lam*right)
        lower = np.minimum(lo, hi)
        ok = g + lower.sum(axis=1) > 1.e-9
        if crossing is not None and -(lower[crossing] @ lam) < -1.e-9:
            ok[crossing] = True
        if not ok.all():
            assert depth < 50
            mid = (left + right)/2 if np.isfinite(right) else left + 1./lam[0]
            check_interval(g, G, lam, left, mid, crossing, depth+1)
            check_interval(g, G, lam, mid, right, crossing, depth+1)

    def stroke(Y, command):
        """Test the expected order, excluding additional events up to full rest."""
        U = energy(Y)
        start = Y.copy()
        target = (sign == command)
        order = np.flatnonzero(mask != target)
        if command < 0:
            order = order[::-1]
        times, visc, t = [], 0., 0.
        for expected in list(order) + [None, None]:
            release = (t == T)
            H, eq = fixed(0 if release else command)
            lam, V = np.linalg.eigh(H)
            assert lam.min() > .99
            z = V.T @ (Y - eq)
            # Contraction of the offset bounds every signed physical gap.
            assert ((sign*distance(eq)).max() + np.sqrt(2)*np.linalg.norm(z))*eps/n < 1.
            W = V*z
            G = (W[0] - W[1:])*(sign*np.where(mask, 1., -1.))[:, None]
            g = margin(eq)
            assert margin(Y).min() > 1.e-9
            dt = np.inf if release else T-t
            if expected is not None:
                def gap(u):
                    return g[expected] + G[expected] @ np.exp(-lam*u)
                assert gap(0.) > 0 and gap(dt) < 0
                dt = brentq(gap, 0., dt, xtol=1.e-14)
                assert G[expected] @ (lam*np.exp(-lam*dt)) > 0
            check_interval(g, G, lam, 0., dt, expected)
            if trace is not None and not release and len(order):
                for u in np.linspace(0., dt, 49):
                    modes = W[0]*np.exp(-lam*u)
                    trace.append(dict(N=N, T=T, command=command, t=t+u,
                        y=eq[0]+modes.sum()+neg_count*a,
                        velocity_over_p=-(lam @ modes)/n,
                        switches=len(times), occupied=int(mask.sum())))
            Y = eq + W @ np.exp(-lam*dt)
            visc += (lam*(-np.expm1(-2*lam*dt))) @ (z*z)/(2*n*n)
            if expected is not None:
                t += dt
                assert t < T and abs(margin(Y)[expected]) < 1.e-10
                times.append(t)
                before = energy(Y)
                mask[expected] = target[expected]
                assert abs(before - energy(Y) - h[expected]) < 1.e-10
            elif not release:
                work = command*(Y[0] - start[0])/n
                t = T
        assert np.all(mask == target) and margin(Y).min() > 0
        err = abs(U + work - energy(Y) - visc - h[order].sum())
        assert err < 1.e-7, err
        return Y, times, work, visc, err

    Y0 = fixed(0)[1]
    Y, pos, up, vp, e1 = stroke(Y0, 1)
    Y, same1, _, _, e2 = stroke(Y, 1)
    Y, neg, un, vn, e3 = stroke(Y, -1)
    Y, same2, _, _, e4 = stroke(Y, -1)
    assert np.allclose(Y0, Y, rtol=0, atol=1.e-12)
    assert len(pos) == len(neg) == N and not same1 and not same2
    expected = (np.log(2./(1.-a)) + np.arange(N)*tau)/n
    upper = .5*np.tanh(T/(2.*N))
    assert h.min() <= a/(2*n) <= upper
    return dict(design="alternating" if alternating else "positive",
                N=N, T=T, epsilon=eps, n=n, tau=tau, a=a,
                switches_per_reversal=N, switches_on_repeat=0,
                switches_after_release=0, first_limit=expected[0],
                first_positive=pos[0], first_negative=neg[0],
                last_limit=expected[-1], last_positive=pos[-1],
                last_negative=neg[-1], max_timing_error=np.max(
                    np.abs(np.asarray([pos,neg])-expected)),
                h_min_over_p2=h.min(), h_limit_over_p2=a/(2*n),
                upper_over_p2=upper, fraction_of_upper=h.min()/upper,
                work_cycle_over_p2=up+un, viscous_cycle_over_p2=vp+vn,
                switch_loss_cycle_over_p2=2*h.sum(),
                max_balance_error_over_p2=max(e1,e2,e3,e4))


if __name__ == '__main__':
    trace = []
    rows = [experiment(N, T, alt, trace=trace if alt and N==12 and T in (3.,24.) else None)
            for alt in (False, True) for N in (1,5,12,25)
            if N > 1 or not alt for T in (3.,2.*N,5.*N)]
    data = Path(__file__).resolve().parents[1] / 'data'
    data.mkdir(exist_ok=True)
    for name, values in [('one_sided',rows),('one_sided_trace',trace)]:
        with (data/(name+'.csv')).open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    for r in rows:
        print(r['design'], r['N'], r['T'], r['last_positive'], r['last_negative'],
              r['max_timing_error'], r['fraction_of_upper'], r['max_balance_error_over_p2'])
