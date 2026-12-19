"""Recompute the paper tables and figures, keeping the archived originals."""
import sys,os,csv,subprocess,shutil,tempfile
from pathlib import Path
if not __debug__:raise RuntimeError("Use standard Python with assertions enabled")
base=Path(__file__).resolve().parent
dest=Path(tempfile.mkdtemp(prefix="replication_",dir=base))
print("Recomputing in",dest,flush=True)
for k in ('code','figures','data'):(dest/k).mkdir()
for q in (base/'code').iterdir():
    if q.suffix in ('.py','.html'):shutil.copy(q,dest/'code'/q.name)
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
suite=['barriers','continuous','exchange','paired','mixed','verify','figures','paired_front',
       'verify_front','atlas','validate_flow','motionfig','build_explorer','space3d','check3d','three_fig','function_axes',
       'arms','register','audit_register','test_corner','repeat','check_repeat','budget','review_figures','return_pair']
suite.extend(['rewrite','audit_rewrite','sharp','commands','site_protocol',
              'ensemble','ens_statistics','ens_validate','ens_reentry','readout','conditional','training_figure',
              'proof_check','reversal','stagger','graded','orthogonal',
              'null_draws','null_compare','null_figure','size_mc','size_validate','size_statistics',
              'noise','audit_noise','noise_pairs','noise_gap','graded_flow','graded_figure',
              'remote','remote_figure','degree_check','limit_checks','check_caps',
              'one_sided','one_sided_figure'])
if '--movie' in sys.argv:suite.extend(['film','film3d'])
for name in suite:
    print('Running '+name+'.py',flush=True)
    with (dest/(name+'.log')).open('w') as out:
        subprocess.run([sys.executable,'code/'+name+'.py']+(['--audit'] if name=='arms' else []),cwd=dest,check=True,env=env,stdout=out)
def table(name):
    with (dest/'data'/(name+'.csv')).open() as fp:return list(csv.DictReader(fp))
b=table('barrier_checks')
assert len(b)==40 and sum(int(r['patterns']) for r in b)==24820
assert sum(int(r['tested_intervals']) for r in b)==109
p=table('paired_checks')
assert len(p)==288 and all(int(r['above'])==int(r['moved'])==2*int(r['n']) for r in p)
assert sum(int(r['S']) for r in table('exchange'))==24960
assert sum(int(r['M']) for r in table('rank_tests'))==10606
assert len(table('paired_scaling'))==63 and len(table('useful_sites'))==36
q=[r for r in table('mixed_networks') if r['priority']=='largest']
assert len(q)==750 and sum(int(r['hit']) for r in q)==7193
tri=[r for r in q if r['N']=='30' and r['family']=='triangular' and r['amplitude']=='0.9' and r['offset']=='0.0']
for key,v in [('single',438),('single_load_multi',200),('single_total_multi',209),('priority_final',131)]:
    assert sum(int(r[key]) for r in tri)==v,key
d=table('flow_ensemble')
assert len(d)==7200
assert sum(int(r['S_on'])+int(r['S_off'])>0 for r in d)==2909
assert sum(int(r['S_off'])>0 for r in d)==300
assert sum(int(r['D'])>0 for r in d)==2873
assert sum(int(r['different']) for r in d)==236
assert max(float(r['bracket_error']) for r in d)<1.e-8
masks={}
for r in d:masks.setdefault(r['seed'],set()).add(r['end_mask'])
assert len(masks)==300 and sum(len(i)>1 for i in masks.values())==207
a=table('flow_angular')
assert len(a)==720
for t,count in [(4.,10),(1.65,9)]:
    e=[r for r in a if float(r['T'])==t]
    assert len({r['end_mask'] for r in e})==count
    if t==4:
        assert [int(e[i]['D']) for i in (345,346)]==[0,12]
        assert int(e[346]['S_off'])==2 and int(e[346]['largest'])==11
assert len(table('crosscheck'))==125
with (dest/'paired_front_data/events.csv').open() as f: events=list(csv.DictReader(f))
assert len(events)==118 and sum(float(r['time'])>1.05 for r in events)==117
assert len(list((dest/'figures').glob('*.pdf')))==23
assert len(table('arms'))==280 and len(table('register'))==176
assert len(table('repeat_actions'))==sum(int(x['directions']) for x in table('repeat_check'))==28752
assert sum(int(x['events']) for x in table('repeat_check'))==48498
assert [int(x['n_reachable']) for x in table('repeat_summary')]==[8,42,98,70]
assert min(float(x['dynamic_lower']) for x in table('repeat_radii') if int(x['state']))>.94
assert abs(float(table('front_budget')[0]['residual']))<1.e-10
ex=table('three_examples')
assert [int(d['D']) for d in ex[:6]]==[2,11,9,12,0,10]
sp=table('three_map')
assert len(sp)==7082 and len(set(d['final_mask'] for d in sp))==18
cube=table('three_cubic')
assert len(cube)==2400 and sum(int(d['D'])>0 for d in cube)==1645
assert sum(int(d['S_release'])>0 for d in cube)==94
assert len(table('three_checks'))==12
q=table('three_axes')
assert len(q)==48 and all(int(r['above'])==2*int(r['n']) and int(r['below'])==int(r['release'])==0 for r in q)
assert max(float(d['max_gap_error']) for d in table('three_profiles'))<1.e-12
assert (dest/'KN_I_Explorer.html').is_file()
from verify_tables import check
check(dest)
diff=[]
for f in sorted((base/'paired_front_data').glob('*.csv')):
    if f.read_bytes()!=(dest/'paired_front_data'/f.name).read_bytes():diff.append(f.name)
for f in sorted((base/'data').glob('*.csv')):
    if f.read_bytes()!=(dest/'data'/f.name).read_bytes():diff.append(f.name)
print('All headline checks passed. File-level CSV differences:',diff)
print('Floating-point kernels and line endings can affect bytewise comparison. See',dest)

