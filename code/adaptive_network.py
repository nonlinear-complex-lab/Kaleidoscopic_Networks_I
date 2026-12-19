"""Hysteretic adaptive network, Python 3 + NumPy only.

    python adaptive_network.py
    python adaptive_network.py --angles 0 60 150 --amplitude 0.9 --trace
    python adaptive_network.py --angles 0 --edges
    python adaptive_network.py --angles 0 180 --sequence --repeat 3
    python adaptive_network.py --angles 0 180 --sequence --reverse --priority last
    python adaptive_network.py --fatigue 0.65 0.75 0.85 0.95 --events 500
    python adaptive_network.py --fatigue 0.85 0.95 --seed 0 --trials 30 --burn 100

Each angle starts from the same relaxed graph unless --sequence is given.
A pulse is a STEP to the specified force, equilibration, then a STEP to zero
and equilibration. The reported alpha* is a separate fixed-graph ramp
prediction. An absent edge can briefly cross its threshold on a ramp and
still be inactive at the step endpoint. Angles are in degrees from +x.
Node names in output are 1-based. Python indices are 0-based.
Seed 566 is an illustrative selected realization, not an ensemble estimate.

In fatigue mode there is no external pulse. The affinity J of each edge
drifts slowly until a threshold is reached. The fast cascade takes zero
slow time. A pattern means the labeled active edge set only, not J.
The drive is deterministic, and a finite record does not establish SOC.
"""
import argparse
from typing import NamedTuple
import numpy as np


class Network(NamedTuple):
    A: np.ndarray       # two-dimensional reference states
    ind: int            # driven node
    i: np.ndarray       # edge endpoints
    j: np.ndarray
    K: np.ndarray       # node anchoring strengths
    k: np.ndarray       # edge stiffnesses
    on: np.ndarray      # formation thresholds
    off: np.ndarray     # rupture thresholds
    inc: np.ndarray     # rows are e_i - e_j
    g0: np.ndarray      # raw initial bonds

    def label(self, e):
        return f"{self.i[e]+1}-{self.j[e]+1}"


class State(NamedTuple):
    g: np.ndarray       # active bonds, indexed in candidate order
    X: np.ndarray       # equilibrium node states
    margin: np.ndarray  # negative iff a switch is allowed
    energy: float


class Event(NamedTuple):
    edge: int
    added: bool
    eligible: int
    violation: float
    drop: float         # actual decrease, including node relaxation


def build(seed=566, nx=6, ny=5):
    """Freeze candidate neighbors on an unperturbed triangular lattice."""
    rng = np.random.default_rng(seed)
    A = np.array([(x-(nx-1)/2 + .5*(y%2) - .25, (y-(ny-1)/2)*3**.5/2)
                  for x in range(nx) for y in range(ny)])
    n = len(A)
    ind = int(np.argmin((A**2).sum(1)))
    i, j = np.where(np.triu(np.linalg.norm(A[:, None]-A, axis=2) < 1.2, 1))
    m = len(i)
    A += rng.uniform(-.095, .095, A.shape)
    inc = np.eye(n)[i] - np.eye(n)[j]
    K = rng.uniform(.6, 1.4, n)
    k = rng.uniform(.25, .80, m)
    on = rng.uniform(.55, .95, m)
    off = on + rng.uniform(.05, .21, m)
    g0 = rng.random(m) < .52
    return Network(A, ind, i, j, K, k, on, off, inc, g0)


def stiffness(p, g):
    return np.diag(p.K) + (p.inc.T * (g*p.k)) @ p.inc


def equilibrium(p, g, force=(0., 0.)):
    """Minimize energy at fixed bonds. Positive margin means stable."""
    rhs = p.K[:, None]*p.A
    rhs[p.ind] += force
    X = np.linalg.solve(stiffness(p, g), rhs)
    d2 = ((X[p.i] - X[p.j])**2).sum(1)
    margin = p.k*np.where(g, p.off**2-d2, d2-p.on**2)
    J = p.k*(p.off**2 + p.on**2)/4
    energy = (.5*np.sum(p.K[:, None]*(X-p.A)**2)
              + np.sum((.5*p.k*d2-J)[g]) - X[p.ind] @ np.asarray(force))
    return State(g.copy(), X, margin, float(energy))


def relax(p, g, force=(0., 0.), priority="largest"):
    """At fixed force, flip one permitted bond at a time until stable."""
    state = equilibrium(p, g, force)
    events = []
    while True:
        choices = np.flatnonzero(state.margin < 0)
        if not len(choices):
            return state, events
        if priority == "largest":
            e = int(np.argmin(state.margin))
        elif priority == "first":
            e = int(choices[0])
        elif priority == "last":
            e = int(choices[-1])
        else:
            raise ValueError("priority must be largest, first or last")
        new_g = state.g.copy()
        new_g[e] = ~new_g[e]
        nxt = equilibrium(p, new_g, force)
        violation = -state.margin[e]
        cost = p.k[e]*(p.off[e]**2 - p.on[e]**2)/4
        # At frozen X, the exact energy drop is cost + violation/2.
        # Re-equilibration can only increase that drop.
        drop = state.energy - nxt.energy
        tol = 1e-11*max(1., abs(state.energy), abs(nxt.energy))
        if drop <= 0 or drop + tol < cost + violation/2:
            raise ArithmeticError("Energy descent failed at edge " + p.label(e))
        events.append(Event(e, bool(new_g[e]), len(choices), violation, drop))
        state = nxt


def direction(angle):
    r = np.deg2rad(angle)
    return np.array([np.cos(r), np.sin(r)])


def stability_radius(p, rest):
    """Minimum threshold over all directions at the driven node.

    The minimum is a distance to the onset of instability (an infimum).
    It does not measure the onset of irreversible macroscopic damage.
    """
    rhs = np.zeros(len(p.K))
    rhs[p.ind] = 1.
    q = p.inc @ np.linalg.solve(stiffness(p, rest.g), rhs)
    d = np.linalg.norm(p.inc @ rest.X, axis=1)
    gap = np.where(rest.g, p.off-d, d-p.on)
    radii = np.divide(np.maximum(0., gap), np.abs(q),
                      out=np.full_like(q, np.inf), where=q != 0)
    return float(radii.min()) if radii.size else np.inf


def first_threshold(p, rest, angle):
    """Return (alpha*, edge) for a ramp from a stable zero-force state.

    Edge separation is d + alpha*q*v. Solve its intersection with the
    threshold circle, taking only crossings into the unstable region.
    """
    v = direction(angle)
    rhs = np.zeros(len(p.K))
    rhs[p.ind] = 1.
    q = p.inc @ np.linalg.solve(stiffness(p, rest.g), rhs)
    d = p.inc @ rest.X
    # Use distance along sign(q)*v to avoid division by q**2.
    along = np.sign(q)*(d @ v)
    cross = d[:, 0]*v[1] - d[:, 1]*v[0]
    disc = np.where(rest.g, p.off, p.on)**2 - cross**2
    root = np.sqrt(np.maximum(0., disc))
    # Existing bonds exit the circle. Missing bonds must enter it.
    length = np.where(rest.g, -along+root, -along-root)
    possible = (q != 0) & (rest.g | ((disc > 0) & (along < 0)))
    alpha = np.full(len(q), np.inf)
    alpha[possible] = np.maximum(0., length[possible])/np.abs(q[possible])
    e = int(np.argmin(alpha))
    return (float(alpha[e]), e) if np.isfinite(alpha[e]) else (np.inf, None)


def pulse(p, rest, angle, amplitude=.9, priority="largest"):
    """Return final state, loaded state, loading events and release events."""
    loaded, up = relax(p, rest.g, amplitude*direction(angle), priority)
    final, down = relax(p, loaded.g, priority=priority)
    return final, loaded, up, down


class Cascade(NamedTuple):
    time: float
    edges: tuple         # chronological edge indices, possibly repeated
    g: np.ndarray        # post-cascade labeled graph
    J: np.ndarray        # affinities at the event, held fixed inside the cascade
    reconfigured: int    # number of edges differing from pre-cascade graph
    min_margin: float    # smallest energy margin just after the cascade
    energy_in: float     # work done by the slow drive since the previous cascade
    energy_out: float    # energy released in this cascade


def fatigue_events(p, initial, eta=.85, limit=500, priority="largest"):
    """Zero-force relaxation under slow bond fatigue and recovery.

    Units set the common relaxation time to one. When A is a bond's
    occupancy, dJ/dt = J0 + eta*(J0-h)*(1-2*A) - J. The choice eta<1
    keeps the formation threshold positive. At fixed G, node equilibrium
    is independent of J. Solve the time of the first crossing exactly.
    If there is no crossing, the graph stays fixed and iteration ends.
    """
    if not 0 <= eta < 1:
        raise ValueError("Use 0 <= eta < 1")
    J0 = p.k*(p.off**2 + p.on**2)/4
    h = p.k*(p.off**2 - p.on**2)/4
    delta = eta*(J0-h)
    J = J0.copy()
    g, X = initial.g.copy(), initial.X.copy()
    now = 0.
    tol = 1e-12

    def cost(X):
        return .5*p.k*((p.inc @ X)**2).sum(1)

    def energy(X, g):
        return .5*np.sum(p.K[:, None]*(X-p.A)**2) + (cost(X)-J)[g].sum()

    for _ in range(limit):
        s = 2.*g-1.
        C = cost(X)
        # Active and inactive margins have opposite dependence on J.
        margin = s*(J-C)+h
        asymptote = s*(J0-C)+h-delta
        can = asymptote < -tol
        if not np.any(can):
            return
        waits = np.full_like(J, np.inf)
        waits[can] = np.log1p(np.maximum(0., margin[can])/(-asymptote[can]))
        first = int(np.argmin(waits))
        dt = waits[first]
        now += dt
        dJ = -np.expm1(-dt)*(J0-s*delta-J)
        energy_in = -dJ[g].sum()
        J += dJ
        # The first crossing triggers even at exact equality. Further
        # flips require strict violations, up to floating point tolerance.
        e = first
        before = g.copy()
        E0 = energy(X, g)
        E = E0
        flips = []
        while True:
            flips.append(e)
            g[e] = ~g[e]
            X = equilibrium(p, g).X  # J is an additive constant at fixed g
            Enew = energy(X, g)
            if Enew > E-h[e]+1e-10:
                raise ArithmeticError("Fatigue energy test failed at "+p.label(e))
            E = Enew
            margin = (2.*g-1.)*(J-cost(X))+h
            choices = np.flatnonzero(margin < -tol)
            if not len(choices):
                break
            if priority == "largest":
                e = int(np.argmin(margin))
            elif priority == "first":
                e = int(choices[0])
            elif priority == "last":
                e = int(choices[-1])
            else:
                raise ValueError("priority must be largest, first or last")
        yield Cascade(now, tuple(flips), g.copy(), J.copy(),
                      int(np.count_nonzero(g ^ before)), float(margin.min()),
                      float(energy_in), float(E0-E))


def components(p, g):
    """Component sizes, including isolated nodes."""
    labels = np.arange(len(p.K))
    for i, j in zip(p.i[g], p.j[g]):
        labels[labels == labels[j]] = labels[i]
    return sorted(np.unique(labels, return_counts=True)[1].tolist(), reverse=True)


def show_edges(p, state):
    print("  edge    active   distance       on      off      margin")
    dist = np.linalg.norm(p.inc @ state.X, axis=1)
    for e in range(len(state.g)):
        print(f"  {p.label(e):<7} {int(state.g[e]):>3}    {dist[e]:9.5f}"
              f"  {p.on[e]:7.5f}  {p.off[e]:7.5f}  {state.margin[e]:10.6f}")


def show_trace(p, phase, events):
    print(f"  {phase}: {len(events)} switches")
    for t, ev in enumerate(events, 1):
        sign = "+" if ev.added else "-"
        print(f"  {t:3d}  {sign}{p.label(ev.edge):<6} eligible={ev.eligible:2d}"
              f"  violation={ev.violation:.7f}  energy drop={ev.drop:.7f}")


def ensemble(args):
    """Count distinct edge patterns over equally long event records."""
    print(f"seeds {args.seed} through {args.seed+args.trials-1}, "
          f"event limit={args.events}, discard first {args.burn}, "
          f"priority={args.priority}")
    print("Only complete records enter the pattern-count quantiles.")
    print("eta   completed   min    q25   median    q75    max")
    for eta in args.fatigue:
        records = []
        for seed in range(args.seed, args.seed+args.trials):
            p = build(seed)
            initial, _ = relax(p, p.g0)
            graphs, count = set(), 0
            for ev in fatigue_events(p, initial, eta, args.events, args.priority):
                count += 1
                if count > args.burn:
                    graphs.add(ev.g.tobytes())
            if count == args.events:
                records.append(len(graphs))
            if args.trace:
                print(f"  seed={seed} events={count} distinct={len(graphs)}")
        summary = "  ".join(f"{x:6.2f}" for x in np.percentile(
            records, [0,25,50,75,100])) if records else "no complete records"
        print(f"{eta:.2f}   {len(records):3d}/{args.trials:<3d}  {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=566)
    parser.add_argument("--angles", type=float, nargs="+", default=list(range(0, 360, 30)))
    parser.add_argument("--amplitude", type=float, default=.9)
    parser.add_argument("--sequence", action="store_true", help="carry state between angles")
    parser.add_argument("--reverse", action="store_true", help="reverse angle order")
    parser.add_argument("--repeat", type=int, default=1,
                        help="repeat the sequence, or each independent pulse on its own final state")
    parser.add_argument("--priority", choices=["largest", "first", "last"], default="largest",
                        help="switch rule after common initialization")
    parser.add_argument("--trace", action="store_true", help="show all switches and energy drops")
    parser.add_argument("--edges", action="store_true", help="show initial and final bond margins")
    parser.add_argument("--fatigue", type=float, nargs="+", metavar="ETA",
                        help="run slow adaptation without pulses, 0 <= ETA < 1")
    parser.add_argument("--events", type=int, default=500, help="cascade limit for each ETA")
    parser.add_argument("--trials", type=int, default=1,
                        help="aggregate fatigue experiments over consecutive seeds")
    parser.add_argument("--burn", type=int, default=0,
                        help="number of initial cascades to skip for ensemble counts")
    args = parser.parse_args()
    if args.repeat < 1 or not np.isfinite(args.amplitude) or args.amplitude < 0:
        parser.error("repeat must be positive and amplitude finite and nonnegative")
    if not np.all(np.isfinite(args.angles)):
        parser.error("angles must be finite")
    if args.events < 1 or any(not 0 <= x < 1 for x in (args.fatigue or [])):
        parser.error("events must be positive and each ETA must lie in [0,1)")
    if args.seed < 0 or args.trials < 1 or not 0 <= args.burn < args.events:
        parser.error("need seed >= 0, trials >= 1 and 0 <= burn < events")
    if args.trials > 1 or args.burn:
        if args.fatigue is None:
            parser.error("--trials and --burn are for --fatigue experiments")
        ensemble(args)
        return

    p = build(args.seed)
    initial, init = relax(p, p.g0)
    print(f"seed={args.seed} nodes={len(p.K)} driven={p.ind+1} "
          f"candidates={len(p.k)} initial bonds={initial.g.sum()} "
          f"components={components(p, initial.g)}")
    if args.trace:
        show_trace(p, "initialization (largest)", init)
    if args.edges:
        show_edges(p, initial)
    if args.fatigue is not None:
        print(f"slow adaptation, no pulses, limit={args.events}, priority={args.priority}")
        print("eta    cascades  patterns  flips   largest  status")
        for eta in args.fatigue:
            graphs, count, flips, biggest = set(), 0, 0, 0
            for ev in fatigue_events(p, initial, eta, args.events, args.priority):
                size = len(ev.edges)
                count += 1
                graphs.add(ev.g.tobytes())
                flips += size
                biggest = max(biggest, size)
                if args.trace:
                    print(f"  {count:4d} t={ev.time:.7f} S={size} "
                          f"changed={ev.reconfigured} min_margin={ev.min_margin:.7g} "
                          f"work={ev.energy_in:.7g} loss={ev.energy_out:.7g} "
                          + " ".join(p.label(e) for e in ev.edges))
            end = "limit reached" if count == args.events else "no further crossing"
            print(f"{eta:4.2f}  {count:8d}  {len(graphs):8d}  {flips:5d}   {biggest:7d}  {end}")
        return
    print(f"amplitude={args.amplitude:g} priority={args.priority} "
          f"mode={'sequence' if args.sequence else 'independent'}")
    print(f"initial minimum threshold over directions = {stability_radius(p, initial):.5f}")
    print("cycle   angle   alpha*   first  load release   +   - diff  radius_after  components")
    angles = args.angles[::-1] if args.reverse else args.angles
    batches = [angles] if args.sequence else [[a] for a in angles]
    for batch in batches:
        rest = initial
        for cycle in range(1, args.repeat+1):
            for a in batch:
                alpha, e = first_threshold(p, rest, a)
                first = "-" if e is None else p.label(e)
                final, _, up, down = pulse(p, rest, a, args.amplitude, args.priority)
                add = np.count_nonzero(final.g & ~rest.g)
                rem = np.count_nonzero(rest.g & ~final.g)
                print(f"{cycle:5d} {a:7.1f} {alpha:8.5f} {first:>7} "
                      f"{len(up):5d} {len(down):7d} {add:3d} {rem:3d} {add+rem:4d}  "
                      f"{stability_radius(p, final):12.5f}  {components(p, final.g)}")
                if args.trace:
                    show_trace(p, "load", up)
                    show_trace(p, "release", down)
                if args.edges:
                    show_edges(p, final)
                rest = final


if __name__ == "__main__":
    main()
