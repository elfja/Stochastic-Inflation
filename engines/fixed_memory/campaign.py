#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np
from model import coefficients,END

def build(profile,dt=None,samples=None,seeds=None):
    smoke=profile=='smoke'
    h=dt or (0.002 if profile in ('smoke','pilot') else 0.0002)
    M=samples or (256 if smoke else 2000 if profile=='pilot' else 50000)
    seedlist=seeds or ([12345] if smoke else [12345,23456,34567] if profile=='pilot' else [12345,23456,34567,45678,56789])
    base=dict(model='plateau',V0=1e-10,beta=5.,phi0=5.5,B0=.01,tau=0.,kernel='ou',mode='fixed',Nmax=10.,dt=h,samples=M,history_interval=.1,times=[2.,6.,10.],end=END,lam=1.,vac=0.)
    jobs=[]
    def add(group,changes,kernels=True):
        for kernel,tau in ([('ou',0),('ou',.2),('ou',1),('md',1)] if kernels else [('ou',0),('ou',1)]):
            for seed in seedlist:
                c=dict(base,group=group,seed=seed,kernel=kernel,tau=tau);c.update(changes);jobs.append(c)
    if smoke:
        add('smoke_fixed',dict(Nmax=.2,times=[.1,.2],history_interval=.02))
        add('smoke_fpt',dict(mode='fpt',phi0=END+.03,Nmax=.2,times=[]),False)
    else:
        add('baseline',{})
        bv=float(coefficients(base['phi0'],base)[1])
        for r in [0.,.1,.3,1.]: add('physical_r'+str(r),dict(B0=r*bv),False)
        add('near_end',dict(phi0=2.,Nmax=1.,times=[.2,.6,1.]))
        add('response_toy',dict(model='linear',phi0=0.,vac=0.,lam=1.))
        add('fpt_baseline',dict(mode='fpt',Nmax=100.,times=[]),False)
        add('fpt_physical',dict(mode='fpt',B0=bv,Nmax=100.,times=[]),False)
        add('baseline_dt_half',dict(dt=h/2),False)
        add('fpt_baseline_dt_half',dict(mode='fpt',Nmax=100.,times=[],dt=h/2),False)
    for c in jobs:
        for value in [c['Nmax']]+c['times']:
            if not np.isclose(value/c['dt'],round(value/c['dt']),atol=1e-8,rtol=0): raise ValueError('Output times and Nmax must be integer multiples of dt')
        if c['samples']<2 or c['dt']<=0: raise ValueError('Invalid samples/dt')
    return jobs
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('profile',choices=['smoke','pilot','production']);p.add_argument('--output',required=True);p.add_argument('--dt',type=float);p.add_argument('--samples',type=int);p.add_argument('--seeds',nargs='+',type=int)
    a=p.parse_args();jobs=build(a.profile,a.dt,a.samples,a.seeds);path=Path(a.output)
    if path.exists(): raise SystemExit('Manifest exists; use a new filename to avoid changing active jobs.')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(jobs,indent=2));print(len(jobs))
