#!/usr/bin/env python3
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from campaign_v5 import make
from diagnostics_v5 import cp_interval,bootstrap_null,distances,deterministic_euler
from model import END
from fpt_linear_reference import evaluate
checks={}
assert len(make('smoke'))==16 and len(make('pilot'))==120 and len(make('fpt'))==40
for profile in ['smoke','pilot','production']:
    jobs=make(profile)
    for seed in {c['seed'] for c in jobs}:
        keys={(c['B0'],c['kernel'],c['tau']) for c in jobs if c['seed']==seed and c['times']==[2.,6.,10.] and c['phi0']==5.5 and c['group'] in ['baseline','paper_B0_0.005','paper_B0_0.02']}
        assert len(keys)==14
checks['complete_paper_grid_all_profiles']=True
assert cp_interval(0,100)[0]==0 and cp_interval(0,100)[1]>0
assert cp_interval(100,100)[1]==1
checks['binomial_endpoints']=True
w=np.random.default_rng(45).normal(size=4000)
assert distances(w,w)==(0.,0.)
a=bootstrap_null(w,400,100,np.random.default_rng(1));b=bootstrap_null(w,1600,100,np.random.default_rng(2))
assert np.all(b.mean(axis=0)<a.mean(axis=0))
checks['null_distance_decreases_with_sample_size']=True
c=make('fpt')[0];coarse=deterministic_euler(c);fine=deterministic_euler(dict(c,dt=c['dt']/2));truth=evaluate(c)['T_classical']
assert abs(fine-truth)<abs(coarse-truth)
checks['deterministic_fpt_converges']=True
for c in make('fpt'):
    if c['group']=='fpt_physical':assert any(d['group']=='fpt_physical_dt_half' and d['seed']==c['seed'] and d['tau']==c['tau'] and d['dt']==c['dt']/2 for d in make('fpt'))
checks['physical_fpt_has_half_dt']=True
print(json.dumps(checks,indent=2))
