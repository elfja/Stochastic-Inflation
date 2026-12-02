#!/usr/bin/env python3
"""Small integration test: corrected FPT summaries with two seeds and two steps."""
import sys,tempfile,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from campaign import build
from run import simulate
from diagnostics_v5 import analyze
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);jobs=[]
    for group,factor in [('fpt_test',1),('fpt_test_dt_half',.5)]:
        for c in build('smoke')[-2:]:
            for seed in [41,42]:jobs.append(dict(c,group=group,dt=c['dt']*factor,seed=seed,samples=32))
    (root/'manifest.json').write_text(json.dumps(jobs))
    for i,c in enumerate(jobs):simulate(c,root/f'job_{i:04d}')
    analyze([root],root/'diagnostics',20)
    def rows(n):
        with (root/'diagnostics'/n).open() as f:return list(csv.DictReader(f))
    r=rows('fpt_ratio_seed_intervals.csv');assert len(r)==6 and all(int(x['n_seeds'])==2 for x in r)
    assert len(rows('fpt_corrected_timestep_comparison.csv'))==4
    assert all(float(r['variance'])>0 for r in rows('fpt_deterministic_reference.csv'))
print(json.dumps({'two_seed_fpt_summary':True,'corrected_half_step_comparison':True}))
