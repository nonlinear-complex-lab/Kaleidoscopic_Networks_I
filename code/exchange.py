"""Numerical checks for the partner-exchange construction.

Run with Python 3.9+ and NumPy:  python code/exchange.py
Paths are relative to this file, so the working directory is immaterial.

All equilibrium checks use the complete stiffness matrix. No exchange order,
component formula or reduced hub system is used to choose a switch. The
expected order, hub formula and endpoint spectra are checked separately.
Each pulse starts from the original matching. The same spacing perturbations
are used across the three families and three pulse values for each m.

Output
    ../data/exchange.csv            one row per pulse experiment
    ../data/exchange_spectra.csv    endpoint diagnostics for every triggered
                                    pair of graphs, one row per family and m
    ../data/exchange_trace.csv      all checked stages for nominal m=5, p=.04
"""
import csv
import os
from pathlib import Path
from typing import NamedTuple

if __name__ == "__main__":
    # Many tiny dense systems. Avoid thread-launch overhead.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / "data"
SEED = 20261218
EPS = 1e-4
PARITY_WEIGHT = 5e-5
TAU = 0.5
TOL = 1e-9
FAMILIES = ("chain", "hub", "parity")
PULSES = (0.04, 0.03, -0.04)


class Model(NamedTuple):
    family: str
    n: int                  # original nodes 0,...,n-1, excluding possible hub
    a: np.ndarray           # actual reference coordinates including possible hub
    kappa: np.ndarray
    permanent: np.ndarray   # weighted adjacency of the permanent edges
    original_a: np.ndarray  # reference coordinates before adding a hub
    initial: np.ndarray     # status of nearest-neighbor edges 0,...,n-2
    on: np.ndarray
    off: np.ndarray


def require(test, message):
    if not test:
        raise AssertionError(message)


def make_model(family, spacing):
    n = len(spacing) + 1
    a0 = np.r_[0., np.cumsum(spacing)]
    a = a0.copy()
    total = n + int(family == "hub")
    kappa = np.ones(total)
    W = np.zeros((total, total))
    if family == "hub":
        a = np.r_[a0 / (1.-TAU), 0.]
        kappa[:n] = 1.-TAU
        kappa[n] = 0.5
        W[:n, n] = W[n, :n] = TAU
    elif family == "parity":
        i = np.arange(n-2)
        W[i, i+2] = W[i+2, i] = PARITY_WEIGHT
    elif family != "chain":
        raise ValueError(f"Unknown family {family}")
    old = (np.arange(n-1) % 2 == 1)
    return Model(family, n, a, kappa, W, a0, old,
                 np.where(old, .30, 1.40), np.where(old, .45, 1.50))


def adjacency(model, g):
    W = model.permanent.copy()
    i = np.flatnonzero(g)
    W[i, i+1] = W[i+1, i] = 1.
    return W


def laplacian(W):
    return np.diag(W.sum(axis=1)) - W


def component_sizes(W):
    remaining = set(range(len(W)))
    sizes = []
    while remaining:
        frontier = [remaining.pop()]
        size = 0
        while frontier:
            v = frontier.pop()
            size += 1
            for j in np.flatnonzero(W[v]):
                if j in remaining:
                    remaining.remove(j)
                    frontier.append(int(j))
        sizes.append(size)
    return sorted(sizes, reverse=True)


def hub_error(model, W, x, force):
    """Independently solve the unlifted system at the identical edge mask."""
    n = model.n
    rhs = model.original_a.copy()
    rhs[0] += force
    plain = np.linalg.solve(np.eye(n) + laplacian(W[:n, :n]), rhs)
    center = TAU * plain.sum() / (model.kappa[n] + TAU*(1.-TAU)*n)
    err = max(abs(x[n]-center),
              np.max(abs(x[:n]-plain-TAU*x[n])),
              np.max(abs(np.diff(x[:n])-np.diff(plain))))
    require(err < TOL, "The lift changed the relative coordinates.")
    return float(err)


def simulate(model, pulse, trace=None):
    """Relax, apply a step force, then remove it. Only active violations act."""
    g = model.initial.copy()
    n = model.n
    J = (model.off**2 + model.on**2)/4.
    h = (model.off**2 - model.on**2)/4.
    counts, sequence = [], []
    min_gap, min_drop_excess = np.inf, np.inf
    max_hub_error = max_degree = solves = 0
    for phase, force in (("initial", 0.), ("load", pulse), ("release", 0.)):
        rhs = model.kappa * model.a
        rhs[0] += force
        previous = None
        changes = 0
        while True:
            W = adjacency(model, g)
            L = laplacian(W)
            x = np.linalg.solve(np.diag(model.kappa)+L, rhs)
            solves += 1
            if model.family == "hub":
                max_hub_error = max(max_hub_error, hub_error(model, W, x, force))
            max_degree = max(max_degree, int(np.count_nonzero(W, axis=1).max()))
            # Independent energy test only within a constant-force stage.
            energy = (.5*np.dot(model.kappa, (x-model.a)**2)
                      + .5*x @ L @ x - J[g].sum() - force*x[0])
            if previous is not None:
                excess = previous - energy - h[sequence[-1]]
                require(excess > 0., "Insufficient energy decrease.")
                min_drop_excess = min(min_drop_excess, float(excess))
            distance = abs(np.diff(x[:n]))
            gap = np.where(g, model.off-distance, distance-model.on)
            min_gap = min(min_gap, float(np.min(abs(gap))))
            eligible = np.flatnonzero(gap < 0)
            require(len(eligible) <= 1, "Simultaneous violations.")
            if trace is not None:
                e = int(eligible[0]) if len(eligible) else None
                trace.append(dict(family=model.family, phase=phase, force=force,
                                  flips_so_far=len(sequence), mask="".join(map(str, g.astype(int))),
                                  eligible=len(eligible), min_signed_gap=float(gap.min()),
                                  next_edge="" if e is None else f"{e}-{e+1}",
                                  action="" if e is None else ("remove" if g[e] else "add")))
            if not len(eligible):
                break
            e = int(eligible[0])
            previous = energy
            sequence.append(e)
            g[e] = not g[e]
            changes += 1
            require(changes <= n-1, "Unexpectedly long event sequence.")
        counts.append(changes)

    triggered = pulse == .04
    expected = list(range(n-1)) if triggered else []
    require(sequence == expected and counts == [0, len(expected), 0],
            f"Incorrect phase or order: {sequence}, {counts}.")
    require(np.array_equal(g, ~model.initial if triggered else model.initial),
            "Incorrect unloaded graph.")
    require(min_gap > TOL, "A threshold test is inconclusive.")
    return g, dict(equilibria=solves, initial=counts[0], loading=counts[1],
                   unloading=counts[2], S=len(sequence), D=int(np.sum(g != model.initial)),
                   max_degree=max_degree, min_abs_distance_gap=min_gap,
                   min_energy_drop_minus_cost=min_drop_excess if sequence else "",
                   max_hub_error=max_hub_error if model.family == "hub" else "")


def compare_endpoints(model, final):
    """Diagonalize the actual matrices at both endpoints of the exchange.

    Equal spectra use reflection-invariant stiffnesses. No conclusion about
    arbitrary asymmetric weights follows from the unweighted graph symmetry.
    """
    n = model.n
    m = (n-1)//2
    W0, W1 = (adjacency(model, g) for g in (model.initial, final))
    perm = np.arange(len(W0))
    perm[:n] = np.arange(n)[::-1]
    require(np.array_equal(W1, W0[np.ix_(perm, perm)]), "Reflection failed.")
    require(np.array_equal(model.kappa, model.kappa[perm]), "Anchors not symmetric.")
    c0, c1 = component_sizes(W0), component_sizes(W1)
    expect = [2]*m+[1] if model.family == "chain" else [len(W0)]
    require(c0 == c1 == expect, "Component sizes incorrect.")
    result = dict(family=model.family, m=m, vertices=len(W0),
                  components=len(c0), largest_component=c0[0])
    for key in ("L", "Lw", "H"):
        def matrix(W):
            if key == "L":
                return laplacian((W > 0).astype(float))
            if key == "Lw":
                return laplacian(W)
            return laplacian(W) + np.diag(model.kappa)

        left = np.linalg.eigvalsh(matrix(W0))
        right = np.linalg.eigvalsh(matrix(W1))
        error = float(np.max(abs(left-right)))
        require(error < TOL, f"{key} endpoint spectra disagree.")
        if key != "H":
            require(np.sum(abs(left) < TOL) == len(c0), "Incorrect Laplacian nullity.")
        else:
            require(left[0] >= min(model.kappa)-TOL, "Anchor lower bound failed.")
        result.update({key+"_max_error": error, key+"_min": float(left[0]),
                       key+"_second": float(left[1]), key+"_max": float(left[-1])})
        if model.family == "hub":
            weight = 1. if key == "L" else TAU
            predicted = np.sort(np.r_[0., np.full(m, weight), np.full(m, 2.+weight),
                                      (n+1)*weight])
            if key == "H":
                predicted += .5
            analytic_error = float(max(np.max(abs(left-predicted)),
                                       np.max(abs(right-predicted))))
            require(analytic_error < TOL, "Incorrect analytical hub spectrum.")
            result[key+"_hub_formula_error"] = analytic_error
        else:
            result[key+"_hub_formula_error"] = ""
    return result


def save(name, records):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    runs, spectra, trace = [], [], []
    for m in range(1, 65):
        nominal = np.ones(2*m)
        nominal[0] = 1.1
        rng = np.random.Generator(np.random.PCG64([SEED, m]))
        perturbed = nominal + rng.uniform(-EPS, EPS, 2*m)
        for profile, spacing in (("nominal", nominal), ("perturbed", perturbed)):
            for family in FAMILIES:
                model = make_model(family, spacing)
                for pulse in PULSES:
                    keep = m == 5 and profile == "nominal" and pulse == .04
                    final, stats = simulate(model, pulse, trace if keep else None)
                    runs.append(dict(family=family, m=m, profile=profile, pulse=pulse,
                                     max_spacing_error=float(np.max(abs(spacing-nominal))),
                                     **stats))
                    # Triggered endpoints have been checked to have the same
                    # masks and weights for both spacing profiles.
                    if profile == "nominal" and pulse == .04:
                        spectra.append(compare_endpoints(model, final))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    save("exchange.csv", runs)
    save("exchange_spectra.csv", spectra)
    save("exchange_trace.csv", trace)
    print(f"{len(runs)} runs, {sum(r['equilibria'] for r in runs)} equilibria, "
          f"{sum(r['S'] for r in runs)} switches, {len(spectra)} endpoint pairs.")
    print(f"Min absolute distance gap {min(r['min_abs_distance_gap'] for r in runs):.10g}")
    print(f"Max hub identity error {max(r['max_hub_error'] or 0 for r in runs):.4g}")
    for key in ("L", "Lw", "H"):
        print(f"{key}: max endpoint discrepancy "
              f"{max(r[key+'_max_error'] for r in spectra):.4g}, max analytic hub error "
              f"{max(r[key+'_hub_formula_error'] or 0 for r in spectra):.4g}")


if __name__ == "__main__":
    main()
