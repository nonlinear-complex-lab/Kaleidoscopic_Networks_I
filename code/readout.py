"""First-switch probes on the 300-network repeated-pulse experiment.

Run python code/readout.py after the primary ensemble enumeration, with
ens_summary.csv and ens_frozen.csv in data/. The experiment first samples
one network uniformly, then trains by random pulses at a fixed amplitude.
Statistics condition on resolved frozen absorption. "trained" means the
prepared network could switch under at least one of its 24 directions.
An independent probe always starts from a fresh copy of the resting mask.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
from mixed import make_graph, FAMILIES
from radius_ensemble import read, save, graphs, run, thaw, EPS, T
from flow import Pulse
import adaptive_network as net

LEVELS = (.6, .9, 1.2)
SEEDS = [s for nx, ny, f, s in graphs()]
INDEX = {s: i for i, s in enumerate(SEEDS)}
NBOOT = 10000


def reprobe(job):
    """Independently integrate at forces just below and above the bounds."""
    nx, ny, family, seed, rows = job
    if not rows:
        return []
    p = make_graph(family, nx, ny, seed)
    output = []
    for row in rows:
        state = net.equilibrium(p, thaw(row['mask'], p))
        for scope in ('all', 'menu'):
            above = 1.001 * row[scope + '_upper']
            below = .999 * row[scope + '_lower']
            angle = row[scope + '_angle']
            assert np.isfinite(above)
            lo = Pulse(p, state, angle, amp=below, T=T, h=.01)
            hi = Pulse(p, state, angle, amp=above, T=T, h=.01)
            assert not lo.events and hi.events
            output.append(dict(seed=seed, mask=row['mask'], scope=scope,
                               angle=angle, p_below=below, p_above=above,
                               S_below=len(lo.events), S_above=len(hi.events),
                               D_above=hi.D, first_time=hi.events[0].end,
                               first_edge=p.label(hi.events[0].edge)))
    return output


def baseline_and_outcomes(states, frozen, summaries):
    """Join threshold estimates and absorption weights by graph and mask."""
    prepared = {r['seed']: r for r in states if r['prepared']}
    assert len(prepared) == len(SEEDS)
    obs = {(r['seed'], r['mask']): r for r in states}
    for (seed, amp), row in summaries.items():
        z = prepared[seed]
        silent = float(row['first_S']) == 0.
        assert (z['menu_lower'] >= amp if silent else z['menu_upper'] < amp)
    cases = []
    for v in frozen:
        seed, amp, wt = int(v['seed']), float(v['amp']), float(v['weight'])
        assert wt > 0
        mask = v['mask']
        r, z, q = obs[seed, mask], prepared[seed], summaries[seed, amp]
        silent = float(q['first_S']) == 0.
        assert silent == bool(r['prepared'])
        assert r['menu_lower'] >= amp
        for scope in ('menu', 'all'):
            # No category used in the tables is ambiguous at this tolerance.
            for cut in (1., 1.05, 1.1, 1.2):
                assert not r[scope + '_lower'] <= cut * amp <= r[scope + '_upper']
        cases.append(dict(N=int(v['N']), family=v['family'], seed=seed,
                          p=amp, mask=mask, weight=wt, complete=int(q['complete']),
                          trained=int(not silent), ratio=r['all_upper']/amp,
                          ratio_menu=r['menu_upper']/amp,
                          baseline=z['all_upper']/amp,
                          baseline_menu=z['menu_upper']/amp))
    return cases


def arrays(rows, *keys):
    return [np.array([r[k] for r in rows]) for k in keys]


def quantile(x, w, q):
    """Left inverse of the weighted empirical distribution."""
    idx = np.argsort(x, kind='stable')
    c = np.cumsum(w[idx])
    return x[idx[np.searchsorted(c, q*c[-1])]]


def statistics(rows):
    x, w, y, z = arrays(rows, 'ratio', 'weight', 'ratio_menu', 'baseline')
    def fraction(test):
        return float(w @ test / w.sum())
    return dict(n_masks=len(x), n_seeds=len(set(r['seed'] for r in rows)),
                mass=w.sum(), below=fraction(x < 1),
                within5=fraction((x >= 1) & (x <= 1.05)),
                within10=fraction((x >= 1) & (x <= 1.1)),
                within20=fraction((x >= 1) & (x <= 1.2)),
                q10=quantile(x, w, .1), q25=quantile(x, w, .25),
                median=quantile(x, w, .5), q75=quantile(x, w, .75),
                q90=quantile(x, w, .9), baseline_median=quantile(z, w, .5),
                menu_median=quantile(y, w, .5), menu_within10=fraction(y <= 1.1),
                changed_more_than10pct=fraction(x > z*1.1))


def graph_bootstrap():
    """Resample networks, keeping all masks and amplitudes in each cluster."""
    rng = np.random.default_rng(19231)
    # graphs() is ordered by size, then family, then 50 independent seeds.
    return rng.multinomial(50, np.full(50, .02), size=(NBOOT, 6)).reshape(NBOOT, 300)


def sensitivity(cases, summaries, boot):
    """Cap sensitivity concerns missing outcomes. Bootstrap concerns sampling."""
    rows = []
    for amp in LEVELS:
        c = [r for r in cases if r['p'] == amp and r['trained']]
        x, w, y = arrays(c, 'ratio', 'weight', 'ratio_menu')
        near = (x >= 1.) & (x <= 1.1)
        A, B = w @ near, w.sum()
        D = sum(float(summaries[s, amp]['unknown']) for s in SEEDS)
        assert D < B
        W = boot[:, [INDEX[r['seed']] for r in c]] * w
        total = W.sum(axis=1)
        assert np.all(total > 0.)
        idx = np.argsort(x)
        j = np.argmax(W[:, idx].cumsum(axis=1) >= total[:, None]/2, axis=1)
        ql, qu = np.quantile(x[idx[j]], [.025, .975])
        fl, fu = np.quantile((W @ near)/total, [.025, .975])
        margin = min(np.min(abs(z - t)) for z in (x, y) for t in (1., 1.1))
        rows.append(dict(p=amp, near_mass=A, trained_mass=B, unresolved=D,
                         frac=A/B, frac_cap_lo=A/(B+D), frac_cap_hi=(A+D)/(B+D),
                         median=quantile(x, w, .5),
                         median_cap_lo=quantile(x, w, .5 - D/(2*B)),
                         median_cap_hi=quantile(x, w, .5 + D/(2*B)),
                         min_cut_distance=margin,
                         bootstrap_frac_lo=fl, bootstrap_frac_hi=fu,
                         bootstrap_median_lo=ql, bootstrap_median_hi=qu))
    save('ens_sensitivity', rows)


def matched_outcomes(cases, boot):
    """Pair complete initially responsive networks at two amplitudes.
    Conditional on the network, training histories are drawn independently.
    """
    by_key = defaultdict(list)
    for r in cases:
        if r['trained'] and r['complete']:
            by_key[r['seed'], r['p']].append(r)
    matched, stats = [], []
    for p, q in combinations(LEVELS, 2):
        group = []
        for seed in SEEDS:
            for r in by_key[seed, p]:
                for s in by_key[seed, q]:
                    a, b = r['ratio']*p, s['ratio']*q
                    group.append(dict(p=p, q=q, seed=seed, family=s['family'],
                                      N=s['N'], weight=r['weight']*s['weight'],
                                      first=r['mask'], second=s['mask'],
                                      rho1=a, rho2=b, ratio=b/a))
        matched.extend(group)
        w, x = arrays(group, 'weight', 'ratio')
        identical = np.array([r['first'] == r['second'] for r in group])
        W = boot[:, [INDEX[r['seed']] for r in group]] * w
        l, h = np.quantile((W @ identical)/W.sum(axis=1), [.025, .975])
        stats.append(dict(p=p, q=q, n_seeds=len(set(r['seed'] for r in group)),
                          mass=w.sum(), same=w @ identical / w.sum(),
                          median=quantile(x, w, .5),
                          increase=w @ (x > 1 + EPS) / w.sum(),
                          bootstrap_same_lo=l, bootstrap_same_hi=h))
    save('ens_paired', matched)
    save('ens_pair_stats', stats)


def build():
    frozen = read('ens_frozen')
    summaries = {(int(v['seed']), float(v['amp'])): v for v in read('ens_summary')}
    assert set(summaries) == {(s, a) for s in SEEDS for a in LEVELS}
    states = run()
    cases = baseline_and_outcomes(states, frozen, summaries)
    save('ens_readout', cases)
    groups = []
    for amp in LEVELS:
        for family in ('all', *FAMILIES):
            group = [x for x in cases if x['p'] == amp and family in ('all', x['family'])]
            for status, subset in (
                ('frozen', group),
                ('initial', [x for x in group if not x['trained']]),
                ('trained', [x for x in group if x['trained']]),
                ('trained_complete', [x for x in group if x['trained'] and x['complete']]),
            ):
                if subset:
                    groups.append(dict(p=amp, family=family, status=status,
                                       **statistics(subset)))
    save('ens_readout_stats', groups)
    boot = graph_bootstrap()
    sensitivity(cases, summaries, boot)
    matched_outcomes(cases, boot)
    pairs = {(int(r['seed']), r['mask']) for r in frozen}
    by_seed = defaultdict(list)
    for r in states:
        if (r['seed'], r['mask']) in pairs:
            by_seed[r['seed']].append(r)
    jobs = [(nx, ny, f, seed, by_seed[seed]) for nx, ny, f, seed in graphs()]
    with ProcessPoolExecutor(max_workers=min(2, int(os.environ.get('KN_WORKERS', 2)))) as pp:
        rows = sum(pp.map(reprobe, jobs), [])
    assert len(rows) == 2 * len(pairs)
    save('ens_reprobe', rows)
    print(len(states), 'network/mask pairs,', len(rows), 'bracketed probe pairs')


if __name__ == '__main__':
    build()
