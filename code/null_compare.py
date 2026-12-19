"""Matched first-switch readout on trained and untrained occupancies.

Run after null_draws.py; writes null_by_network.csv, null_summary.csv,
and null_contrasts.csv. Bootstrap draws use 50 networks in each of six
size-by-family strata and keep a parent's entire profile together.
"""
from null_draws import read, save, graphs, targets, DRAWS
import numpy as np
from collections import defaultdict
from radius_ensemble import EPS

LEVELS = (.60, .90, 1.20)
INDEX = {s: i for i, (_, _, _, s) in enumerate(graphs())}
SCOPES = ('all', 'menu')


def selected():
    """Return lists of accepted radii, preserving occupancy multiplicity."""
    levels = targets()
    seen = set()
    control = defaultdict(list)
    for r in read('null_draws'):
        s, i = int(r['seed']), int(r['draw'])
        assert s in levels and 0 <= i < DRAWS and (s, i) not in seen
        seen.add((s, i))
        if not r['menu_upper']:
            assert float(r['release_upper']) < min(levels[s])*(1-1.e-7)
            continue
        a, m = float(r['all_upper']), float(r['menu_upper'])
        for p in levels[s]:
            if m < p:
                continue
            assert float(r['menu_lower']) >= p
            for x in (a, m):
                for threshold in (p, 1.1*p):
                    assert not x/(1+EPS) <= threshold <= x
            control[s, p].append((a/p, m/p, 1.))
    assert len(seen) == DRAWS*len(levels)
    return control


def distributions():
    """Lists store (all-angle ratio, menu ratio, weight)."""
    matched, initial, info = defaultdict(list), defaultdict(list), {}
    for r in read('ens_readout'):
        s, p = int(r['seed']), float(r['p'])
        population = matched if int(r['trained']) else initial
        population[s, p].append((float(r['ratio']), float(r['ratio_menu']),
                                 float(r['weight'])))
        info[s, p] = (r['family'], int(r['N']), int(r['complete']))
    control = selected()
    out = defaultdict(list)
    pairs = []
    for key, new in sorted(matched.items()):
        s, p = key
        redrawn = control[key]
        assert redrawn, 'At least one accepted redraw required for every parent'
        weight = sum(z[2] for z in new)
        out[p, 'new'].extend(new)
        out[p, 'redraw'].extend((a, m, weight/len(redrawn)) for a, m, _ in redrawn)
        family, n, complete = info[key]
        row = dict(p=p, seed=s, family=family, N=n, complete=complete,
                   weight=weight, accepted=len(redrawn), draws=DRAWS)
        for j, scope in enumerate(SCOPES):
            for group, obs in [('new', new), ('redraw', redrawn)]:
                z = np.array(obs)
                row[group+'_'+scope] = np.average(
                    (1 <= z[:, j]) & (z[:, j] <= 1.1), weights=z[:, 2])
        pairs.append(row)
    for (s, p), rows in initial.items():
        assert len(rows) == 1 and abs(rows[0][2]-1) < 1.e-10
        out[p, 'initial'].extend(rows)
    return out, pairs


def summarize(out, pairs):
    rows = []
    for p in LEVELS:
        for group in ('new', 'redraw', 'initial'):
            obs = np.array(out[p, group])
            w = obs[:, 2]
            n = len(obs) if group == 'initial' else sum(z['p'] == p for z in pairs)
            row = dict(p=p, group=group, n_networks=n, n_obs=len(w), mass=w.sum())
            for j, scope in enumerate(SCOPES):
                x = obs[:, j]
                ix = np.argsort(x)
                pos = np.searchsorted(np.cumsum(w[ix]), w.sum()*np.array([.25, .5, .75]))
                q = x[ix[pos]]
                row.update({scope+'_abs_median': p*q[1], scope+'_ratio_median': q[1],
                            scope+'_q25': q[0], scope+'_q75': q[2],
                            scope+'_band': np.average((1 <= x) & (x <= 1.1), weights=w)})
            rows.append(row)
    save('null_summary', rows)


def contrasts(pairs):
    """Difference in band fractions, new minus untrained conditional redraw.

    The Hoeffding radius conditions on all accepted counts and the observed
    transition rows. It pertains only to independent occupancy Monte Carlo.
    Paired network bootstrap percentiles are a distinct sampling diagnostic.
    """
    rng = np.random.default_rng(19231)
    boot = rng.multinomial(50, np.full(50, .02), size=(10000, 6)).reshape(10000, 300)
    unresolved = defaultdict(float)
    for r in read('ens_summary'):
        unresolved[float(r['amp'])] += float(r['unknown'])
    rows = []
    for p in LEVELS:
        group = [r for r in pairs if r['p'] == p]
        col = lambda k: np.array([r[k] for r in group])
        W, count = col('weight'), col('accepted')
        w = W/W.sum()
        b = boot[:, [INDEX[r['seed']] for r in group]] * w
        assert np.min(b.sum(axis=1)) > 0.
        half = np.sqrt(.5*np.log(40.)*np.sum(w*w/count))
        for scope in SCOPES:
            d = col('new_'+scope) - col('redraw_'+scope)
            delta = w @ d
            lo, hi = np.quantile((b @ d)/b.sum(axis=1), [.025, .975])
            unknown = unresolved[p]
            rows.append(dict(p=p, scope=scope, n=len(group), mass=W.sum(),
                             n_complete=int(col('complete').sum()), min_accepted=count.min(),
                             median_accepted=np.median(count), max_accepted=count.max(),
                             total_accepted=count.sum(), delta=delta,
                             paired_boot_lo=lo, paired_boot_hi=hi,
                             redraw_hoeffding95=half,
                             delta_complete=np.average(d, weights=W*col('complete')),
                             cap_lo=(W @ d-unknown)/(W.sum()+unknown),
                             cap_hi=(W @ d+unknown)/(W.sum()+unknown)))
    save('null_contrasts', rows)


if __name__ == '__main__':
    groups, pairs = distributions()
    save('null_by_network', pairs)
    summarize(groups, pairs)
    contrasts(pairs)
