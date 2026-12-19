"""Compare event sequences and energy budgets under two independent solvers.

Run inside code/ beside audit_flow.py, flow.py, and adaptive_network.py.
    python check_reference.py --durations .5 1 2 4 > crosscheck.csv
"""
import argparse
import csv
import sys

import numpy as np

import audit_flow
import flow


def compare_reference(seed, nx, ny, angle, amplitude, duration, h=.025, max_step=.04):
    net, state = flow.start(seed, nx, ny)
    z = flow.Pulse(net, state, angle, amplitude, T=duration, h=h, tail=28.)
    r = audit_flow.audit(seed,nx,ny,angle,amplitude,duration,max_step=max_step)
    if not r['tail_certified'] or r['final_mask'] != audit_flow.mask(z.g):
        raise ArithmeticError('Final graph mismatch or unverified tail')
    events = r['events']
    if [e['index'] for e in events] != [a.edge for a in z.events]:
        raise ArithmeticError('Different sequences of switches')
    if [e['kind'] for e in events] != ['break' if a.g[a.edge] else 'form' for a in z.events]:
        raise ArithmeticError('Different switch types')
    if r['S_load'] != sum(a.end < duration for a in z.events):
        raise ArithmeticError('Different number of loading events')
    t_err = max((abs(e['time'] - a.end) for e,a in zip(events,z.events)),default=0.)
    x_err = np.max(np.abs(z.at(duration+28.)[0] - np.asarray(r['terminal_position'])))
    budget_err = max(abs(z.W-r['work']),abs(z.Q-r['flow_loss']),abs(z.J-r['jump_loss']))
    if max(t_err,x_err,budget_err)>1e-8:
        raise ArithmeticError('Excessive discrepancy')
    out = {k:r[k] for k in ('seed','nx','ny','angle','amplitude','duration','S_load','S_release','D','final_mask')}
    out.update(time_error=t_err, position_error=x_err, energy_terms_error=budget_err,
               dop853_budget_error=r['max_budget_error'], spectral_budget_error=z.error,
               tail_slack=r['min_terminal_gap']-np.sqrt(2)*r['residual_to_equilibrium'])
    return out


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--seed',type=int,default=566)
    a.add_argument('--nx',type=int,default=6)
    a.add_argument('--ny',type=int,default=5)
    a.add_argument('--amplitude',type=float,default=.9)
    a.add_argument('--durations',type=float,nargs='+',default=[.5,1.,2.,4.])
    a.add_argument('--angles',type=float,nargs='+',default=list(range(0,360,15)))
    a.add_argument('--max-step',type=float,default=.04)
    a.add_argument('--h',type=float,default=.025)
    args=a.parse_args()
    writer=None
    for dur in args.durations:
        for theta in args.angles:
            row=compare_reference(args.seed,args.nx,args.ny,theta,args.amplitude,dur,args.h,args.max_step)
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
