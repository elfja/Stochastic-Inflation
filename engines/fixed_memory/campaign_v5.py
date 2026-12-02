#!/usr/bin/env python3
"""Complete paper grid plus focused first-passage convergence campaign."""
import argparse,json
from pathlib import Path
from campaign import build
from model import coefficients

def make(profile, samples=None, dt=None, seeds=None):
    if profile=='fpt':
        seeds=seeds or [12345,23456,34567,45678,56789]
        base=build('pilot',dt or .002,samples or 20000,seeds)
        jobs=[c for c in base if c['group'] in ['fpt_baseline','fpt_baseline_dt_half','fpt_physical']]
        jobs += [dict(c,group='fpt_physical_dt_half',dt=c['dt']/2) for c in jobs if c['group']=='fpt_physical']
        return jobs
    if profile=='smoke':
        jobs=[dict(build('pilot',dt or .02,samples or 64,seeds or [12345])[0],group='baseline',tau=0.)]
    else:
        jobs=build(profile,dt,samples,seeds)
        jobs += [dict(c,group='fpt_physical_dt_half',dt=c['dt']/2) for c in jobs if c['group']=='fpt_physical']
    bases=[c for c in jobs if c['group']=='baseline' and c['tau']==0]
    for b in bases:
        for amp,taus,kernel in [(.01,[0,.05,.1,.2,.5,1],'ou'),(.005,[0,.2,1],'ou'),(.02,[0,.2,1],'ou'),(.01,[.2,1],'md')]:
            for tau in taus:
                c=dict(b,B0=amp,tau=tau,kernel=kernel,group='baseline' if amp==.01 else 'paper_B0_'+str(amp))
                if not any(all(j[k]==c[k] for k in ['group','seed','tau','kernel','B0']) for j in jobs):jobs.append(c)
    if profile=='smoke':jobs+=build('smoke',.002,samples or 64,seeds or [12345])[-2:]
    return jobs
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('profile',choices=['smoke','pilot','production','fpt']);p.add_argument('--output',required=True);p.add_argument('--samples',type=int);p.add_argument('--dt',type=float);p.add_argument('--seeds',nargs='+',type=int)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise SystemExit('Manifest exists. Use a fresh output directory.')
    jobs=make(a.profile,a.samples,a.dt,a.seeds)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(jobs,indent=2));print(len(jobs))
