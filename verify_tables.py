"""Validate the released data and the new headline counts without simulating."""
import csv
from math import exp, tanh, log, isclose
if not __debug__:
    raise RuntimeError("Use standard Python with assertions enabled.")
from pathlib import Path
root=Path(__file__).resolve().parent
def check(root):
    def read(n):
        with (root/'data'/(n+'.csv')).open() as fp:return list(csv.DictReader(fp))
    d=read('ens_summary')+read('ens_summary_extra')
    assert len(d)==7500==len(set((r['seed'],r['amp']) for r in d))
    assert sum(int(r['complete']) for r in d)==7220 and sum(int(r['processed']) for r in d)==106749
    assert max(abs(float(r['frozen'])+float(r['active'])+float(r['unknown'])-1) for r in d)<1e-7
    v=read('ens_validation')
    assert sum(int(r['directions']) for r in v)==41088 and not any(int(r['different_mask']) or int(r['different_count']) for r in v)
    assert len(read('ens_reprobe'))==884
    assert len(read('ens_reentry'))==18
    assert len(read('site_paths'))==1800
    assert len(read('rewrite'))==5120 and len(read('sharp'))==28
    assert len(read('ens_curve'))==25
    for a,n,L,U in [(0.6,300,.84558,.84558),(.9,290,.61595,.62873),(1.2,282,.35870,.40125)]:
        q=[r for r in d if float(r['amp'])==a]
        assert len(q)==300 and sum(int(r['complete']) for r in q)==n
        lo=sum(float(r['frozen']) for r in q)/300
        hi=1-sum(float(r['active']) for r in q)/300
        print(a,n,lo,hi)
        assert abs(lo-L)<2.e-5 and abs(hi-U)<2.e-5
    for name,n in [('turn_lo',34),('turn_hi',58)]:
        assert sum(float(r[name])>.1000000001 for r in read('ens_turns'))==n
    for x in read('ens_sensitivity'):assert float(x['frac_cap_hi'])<.45
    conditional={float(r['p']):r for r in read('ens_conditional')}
    for a,n,L,U in [(.60,177,.73827,.73827),(.90,209,.46394,.48561),(1.2,240,.21484,.28130)]:
        r=conditional[a]
        assert int(r['react_n'])==n and int(r['same_n'])==177
        assert abs(float(r['same_lo'])-L)<1e-5 and abs(float(r['same_hi'])-U)<1e-5
    assert len(read('null_draws'))==78336
    nd=[x for x in read('null_contrasts') if x['scope']=='menu']
    assert len(nd)==3 and all(int(x['min_accepted'])>0 and float(x['paired_boot_lo'])<=0<=float(x['paired_boot_hi']) for x in nd)
    assert [round(float(x['delta'])*100,1) for x in nd]==[-1.2,4.2,.8]
    for name,n in [('reversal',80),('stagger',8),('graded',24),('orthogonal',2868)]:
        assert len(read(name))==n,name
    for x in read('reversal'):
        assert int(x['S_flow'])==int(x['S_each_static'])==2*int(x['m'])*(x['initial']!=x['target'])
    assert all(x['M']==x['switches_per_reversal'] and not int(x['switches_after_release']) for x in read('stagger'))
    assert all(float(x['time_upper'])<float(x['T']) for x in read('graded'))
    assert sum(int(x['weight']) for x in read('orthogonal'))==3361896
    assert sum(int(x['switches']) for x in read('orthogonal'))==7228
    z=read('size_mc')
    assert len(z)==15000 and sum(int(x['trials']) for x in z)==240000
    assert sum(256<int(x['t'+str(j)])<=1024 for x in z for j in range(16))==87
    assert not any(int(x['mismatch']) for x in read('size_validation'))
    cut=sorted((int(x['N']),round(float(x['width']),2)) for x in read('size_crossings') if x['horizon']=='1024' and x['group']=='all')
    assert cut==[(30,.2),(64,.2),(128,.25),(256,.25)]
    assert len(read('noise_exit'))==716*4*3
    a=sorted((float(x['amp']),round(float(x['conditional32']),3)) for x in read('noise_summary') if x['group']=='all' and float(x['dt'])==.0125 and float(x['ratio'])==.01)
    assert a==[(.6,.549),(.9,.609),(1.2,.704)]
    stars=read('one_sided')
    cases={(design,N,T) for design in ('positive','alternating')
           for N in (1,5,12,25) if N>1 or design=='positive'
           for T in (3.,2.*N,5.*N)}
    assert len(stars)==len(cases)
    assert {(r['design'],int(r['N']),float(r['T'])) for r in stars}==cases
    for r in stars:
        N,T=int(r['N']),float(r['T'])
        n=max(1.,N**(2/3)/T)
        tau=(n*T-log(2.))/N
        a=tanh(tau/2)
        upper=.5*tanh(T/(2*N))
        limit=a/(2*n)
        assert isclose(float(r['upper_over_p2']),upper)
        assert isclose(float(r['h_limit_over_p2']),limit)
        h=float(r['h_min_over_p2'])
        assert 0<h<=limit<=upper and isclose(float(r['fraction_of_upper']),h/upper)
        assert int(r['switches_per_reversal'])==N
        assert int(r['switches_after_release'])==int(r['switches_on_repeat'])==0
        for command in ('positive','negative'):
            assert 0<float(r['first_'+command])<=float(r['last_'+command])<T
        assert float(r['max_balance_error_over_p2'])<1.e-7
        assert abs(float(r['work_cycle_over_p2'])-float(r['viscous_cycle_over_p2'])
                   -float(r['switch_loss_cycle_over_p2']))<2.e-7
    trace=read('one_sided_trace')
    assert {(int(r['N']),float(r['T']),int(r['command'])) for r in trace}=={
        (12,T,c) for T in (3.,24.) for c in (1,-1)}
    for T in (3.,24.):
        for c in (1,-1):
            path=[r for r in trace if float(r['T'])==T and int(r['command'])==c]
            assert {int(r['switches']) for r in path}==set(range(13))
            assert all(int(r['occupied'])==6+int(r['switches'])%2 for r in path)
            assert float(path[0]['t'])==0 and isclose(float(path[-1]['t']),T)
            assert all(float(r['t']) <= float(u['t']) + 1.e-12 for r,u in zip(path,path[1:]))
    g=read('graded_runs')
    assert [int(x['n']) for x in g]==[10,10,10,10,20,40]
    assert all(int(x['switches'])==int(x['M'])==2*int(x['n'])**3 and int(x['release_switches'])==0 for x in g)
    assert [round(100*float(x['loss_over_work']),1) for x in g[-3:]]==[45.,47.8,49.]
    assert all(abs(float(x['last'])-1.89696)<1.e-5 for x in g[:4])
    assert float(read('graded_audit')[0]['max_time_shift'])<1.e-9
    trees=read('remote')
    assert [int(x['m']) for x in trees]==[4,8,16,32]
    for x in trees:
        m=int(x['m'])
        assert int(x['max_degree'])==3 and int(x['switches_per_reversal'])==2*m
        assert int(x['switches_on_repeat'])==int(x['switches_after_release'])==0
        assert float(x['max_time_shift'])<1.e-9 and float(x['max_energy_residual'])<1.e-9
        assert float(x['h_min'])>=(float(x['p'])*(1-exp(-float(x['T']))))**2/(128*(2*m-1)**2)
    assert len(read('noise_gap'))==716 and len(read('noise_gap_exit'))==716*4*3
    a=sorted((float(x['amp']),round(float(x['conditional32']),3)) for x in read('noise_gap_summary') if x['group']=='all' and float(x['dt'])==.0125 and float(x['ratio'])==.01)
    assert a==[(.6,.997),(.9,.998),(1.2,.997)]
    print("Numerical summary checks passed.")
if __name__=='__main__':check(root)

