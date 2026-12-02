#!/usr/bin/env python3
"""Prepare immutable memory/FPT campaigns; no simulations at preparation time."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from model import END,coefficients
from memory_model import background_reference

def build(profile,suite,long_memory=False,dt_scale=1.):
    samples,seeds={'smoke':(128,[12345]),'pilot':(2000,[12345,23456,34567]),'production':(20000,[12345+11111*i for i in range(10)])}[profile]
    base=dict(model='linear',mode='fpt',lam=1.,vac=.2,B0=1.,phi0=1.,end=0.,V0=1e-10,beta=5.,initial='stationary',joint_samples=1024)
    jobs=[];refs=[]
    def add(c):
        for seed in seeds:jobs.append(dict(c,samples=samples,seed=seed))
    if suite in ['A','all']:
        taus=[.1,1.] if profile=='smoke' else [.03,.1,.3,1.,3.]
        for tau,initial in [(t,'stationary') for t in taus]+([(1.,'zero')] if profile!='smoke' else []):
            alpha=1/(1+tau)
            for dt in ([.02,.01] if profile=='smoke' else [.001,.0005]):
                for control in ['colored','white_equal','white_matched']:
                    c=dict(base,suite='A',target_tau=tau,initial=initial,tau=tau if control=='colored' else 0.,
                           B0=np.sqrt(alpha) if control=='white_matched' else 1.,control=control,dt=dt,Nmax=30.,history_interval=.1,times=[1.,3.,10.,30.],match_alpha=alpha,match_time=None,
                           match_definition='stationary source variance; same match also used for zero initial noise')
                    add(c)
                    # Unabsorbed reference for every FPT configuration.
                    add(dict(c,mode='fixed'))
    if suite in ['B','all']:
        taus=[1.] if profile=='smoke' else [.2,1.,3.,10.]+([65.] if long_memory else [])
        inits=[(t,'stationary') for t in taus]+([(t,'zero') for t in taus if t>=10] if profile!='smoke' else [])
        physical=float(coefficients(5.5,dict(base,model='plateau'))[1])
        strengths=[.01,physical] if profile=='production' else [.01]
        for tau,initial in inits:
            refc=dict(base,model='plateau',phi0=5.5,target_tau=tau,initial=initial)
            T,alpha,sol=background_reference(refc)
            grid=np.linspace(0,T,301);p=sol.sol(grid)[0];ap=coefficients(p,refc)[2]
            refs.append(dict(tau=tau,initial=initial,Tdet=T,alpha=alpha,N=grid.tolist(),phi=p.tolist(),chi=(abs(ap)*tau).tolist()))
            for B in strengths:
                for dt in ([.02,.01] if profile=='smoke' else [.01,.005]):
                    for control in ['colored','white_equal','white_matched']:
                        add(dict(base,model='plateau',suite='B',target_tau=tau,initial=initial,tau=tau if control=='colored' else 0.,
                                 phi0=5.5,end=float(END),B0=B*np.sqrt(alpha) if control=='white_matched' else B,source_B0=B,
                                 control=control,dt=dt,Nmax=120.,history_interval=.2,times=[2.,10.,40.,60.,64.,80.,120.],
                                 match_alpha=alpha,match_time=T,match_definition='source-only linearized variance along deterministic background at Tdet; vacuum unchanged'))
    for c in jobs: c['dt']*=dt_scale
    return jobs,refs

def prepare(profile,suite,out,long_memory=False,dt_scale=1.):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    jobs,refs=build(profile,suite,long_memory,dt_scale)
    payload=json.dumps(jobs,indent=2)
    if (out/'manifest.json').exists():
        if (out/'manifest.json').read_text()!=payload:raise ValueError('Existing campaign differs; choose new directory')
        if not (out/'code/run_memory.py').exists():raise ValueError('Incomplete preparation; choose a new directory')
        print(len(jobs));return
    if any(out.iterdir()):raise ValueError('New campaign directory must be empty')
    (out/'manifest.json').write_text(payload);(out/'background_reference.json').write_text(json.dumps(refs))
    code=out/'code';code.mkdir()
    for f in Path(__file__).resolve().parent.iterdir():
        if f.is_file() and f.suffix in ['.py','.sh','.txt','.md']:shutil.copy2(f,code/f.name)
    refsdir=Path(__file__).resolve().parent/'reference_figures_v5'
    if refsdir.exists():shutil.copytree(refsdir,code/'reference_figures_v5')
    print(len(jobs))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('profile',choices=['smoke','pilot','production']);p.add_argument('suite',choices=['A','B','all']);p.add_argument('out');p.add_argument('--long-memory',action='store_true');p.add_argument('--dt-scale',type=float,choices=[1.,.5,.25],default=1.);a=p.parse_args();prepare(a.profile,a.suite,a.out,a.long_memory,a.dt_scale)
