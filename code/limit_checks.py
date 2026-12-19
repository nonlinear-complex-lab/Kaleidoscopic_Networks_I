"""Check finite instances of the cost estimates using only standard Python.

These calculations use the deposited pulse, event and tree tables. They
complement the proofs and leave the supplied data unchanged.
"""
from collections import defaultdict
from csv import DictReader
from fractions import Fraction as Q
from math import ceil, exp, fsum, isclose, tanh, log
from pathlib import Path

from degree_check import integral

DATA = Path(__file__).resolve().parents[1] / "data"


def table(name):
    with (DATA / (name + ".csv")).open(newline="") as f:
        yield from DictReader(f)


def envelope(n, time, p, kappa):
    """Total switching budget including the change in resting energy."""
    if n == 0:
        return 0.0
    return n * p**2 * tanh(kappa * time / (2*n)) / (2*kappa)


def check_pulses():
    # See adaptive_network.build for the 0.6 lower bound and repeat.batch
    # for the common rectangular hold of length 4.
    kappa, T = 0.6, 4.0
    U = {(r["amp"], r["menu"], r["state"]): float(r["energy"])
         for r in table("repeat_states")}
    groups = defaultdict(list)
    for r in table("repeat_actions"):
        amp, menu = r["amp"], r["menu"]
        n, p = int(r["S"]), float(amp)
        delta = U[amp, menu, r["target"]] - U[amp, menu, r["source"]]
        debit = delta + float(r["loss_switch"])
        assert abs(debit - float(r["work"]) + float(r["loss_flow"])) < 1.e-9
        if n == 0:
            assert r["source"] == r["target"] and debit == 0
        cap = envelope(n, T, p, kappa)
        assert debit <= cap + 1.e-9
        groups[amp, menu].append((n, cap))

    total = active = 0
    for (amp, _), group in groups.items():
        a = sum(n > 0 for n, _ in group)
        z = sum(n for n, _ in group)
        assert 0 < a < len(group)
        p = float(amp)
        # Jensen's inequality pools only the holds with at least one event.
        pooled = envelope(z, a*T, p, kappa)
        assert fsum(cap for _, cap in group) <= pooled + 1.e-9
        assert pooled <= envelope(z, len(group)*T, p, kappa)
        assert pooled <= a*T*p**2/4 + 1.e-9
        total += len(group)
        active += a
    assert total == 28752 and len(groups) == 4
    print("Checked", total, "pulse budgets including", active, "active pulses.")


def check_intervals():
    # The first n=10 graded star has four reflected reversals. Equal resting
    # energies make its per-reversal debit equal to the switching loss.
    events = defaultdict(list)
    for e in table("graded_events"):
        events[e["stroke"]].append(float(e["time"]))
    assert len(events) == 4
    for r in table("graded_runs"):
        if r["n"] != "10":
            continue
        times = events[r["stroke"]]
        n, p, T = int(r["switches"]), float(r["p"]), float(r["T"])
        assert len(times) == n and times[-1] < T
        spans = [b-a for a, b in zip([0.] + times, times)]
        assert min(spans) >= 0
        raw = fsum(envelope(1, t, p, 1) for t in spans)
        assert float(r["loss"]) <= raw + 1.e-13
        assert raw <= envelope(n, times[-1], p, 1) + 1.e-13
        assert envelope(n, times[-1], p, 1) <= envelope(n, T, p, 1)
    print("Checked the Jensen bound on four graded-star event sequences.")


def check_masks():
    # A local mask sequence in which each of d incident edges changes once
    # has at most d+1 distinct masks. Integrate the optimal linear residuals.
    count = 0
    for d in range(13):
        for K in range(1, d+2):
            for t in (Q(1, 5), Q(3), Q(7, 2)):
                for widths in ([1]*K, list(range(1, K+1))):
                    a = error = Q(0)
                    for w in widths:
                        b = a + w*t/sum(widths)
                        error += integral(Q(1), a, b, (a+b)/4)
                        a = b
                    assert a == t
                    exact = t**3/(48*K**2)
                    assert error >= exact
                    assert (error == exact) == (len(set(widths)) == 1)
                    assert exact >= t**3/(48*(d+1)**2) >= t**3/(48*4**d)
                    count += 1
    def power(K):
        t = Q(3)
        return t/4 - t**3/(48*K**2*(1+t)**2)
    assert power(1) == Q(183, 256) and power(1) < power(4) < power(8)
    print("Checked", count, "local interval partitions exactly.")
    print("T=3 power coefficients for 1, 4 and 8 masks:",
          *(float(power(K)) for K in (1, 4, 8)))


def check_trees():
    count = 0
    for r in table("remote"):
        M, d = int(r["switches_per_reversal"]), int(r["max_degree"])
        gamma, k, p, T = (float(r[key]) for key in ("gamma", "k", "p", "T"))
        width = gamma*p
        tension = k*(1 + width/2)
        h = float(r["h_min"])
        assert int(r["switches_after_release"]) == 0
        assert isclose(k, width/16) and isclose(h, k*width/2)
        assert h <= tension*width/2
        assert gamma <= (1-exp(-T))/(M//2) + 1.e-13
        # Continuous point pulses, unit anchor lower bound. Here M is the
        # mean number of switches on the alternating two-state orbit.
        assert M*h <= d*tension*(p + M*tension)
        assert M*h <= d*k*(p + M*k)  # mean of the two threshold tensions
        count += 1
    assert count == 4
    print("Checked threshold widths and rupture tensions on", count, "trees.")


def check_targets():
    # Rounding a real target M up to N=ceil(M) changes the ceiling
    # by a factor between M/N and 1, uniformly across all hold lengths.
    count = 0
    for i in range(20, 2001):
        M = Q(i, 20)
        N = ceil(M)
        assert M <= N < M + 1
        for T in (Q(1, 100), Q(1, 3), M, 2*M, 100*M):
            top = envelope(1, float(T/M), 1., 1.)
            rounded = envelope(1, float(T/N), 1., 1.)
            assert float(M/N)*top - 1.e-14 <= rounded <= top + 1.e-14
            assert top <= min(.5, float(T/M)/4)
            power = N**(2/3)
            nu = max(1., power/float(T))
            lower = tanh((nu*float(T)-log(2))/(2*N))/(2*nu)
            guarantee = float(M/N)*(1-log(2)/power)*(1-1/(12*power))
            assert 0 < guarantee <= lower/top + 1.e-13
            assert lower/top <= 1. + 1.e-13
            nu = max(1.,2*N/float(T))
            simple = tanh((nu*float(T)-log(2))/(2*N))/(2*nu)
            assert simple >= min(1.,float(T/M))/16 - 1.e-14
            count += 1
    print("Checked", count, "target and duration pairs.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    check_pulses()
    check_intervals()
    check_masks()
    check_trees()
    check_targets()
