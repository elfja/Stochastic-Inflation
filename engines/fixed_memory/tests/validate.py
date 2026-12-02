#!/usr/bin/env python3
import sys,tempfile,pickle,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.integrate import quad
from campaign import build
from model import free_variance,continuous_reference,coefficients,END
from run import simulate
from analyze import fpt_stats
import legacy_v3 as old

checks={}
# Integration of each covariance is independent of the free-variance expression.
for kernel in ['ou','md']:
    for T,tau in [(2.,1.),(10.,.2)]:
        C=lambda u: .01**2/(2*tau)*np.exp(-u/tau) if kernel=='ou' else .01**2/(2*tau)/np.cosh(u/tau)**2
        value=2*quad(lambda u:(T-u)*C(u),0,T,epsabs=1e-15)[0]
        assert np.isclose(value,free_variance(T,.01,tau,kernel),rtol=1e-10)
checks['free_kernel_integrals']=True
# Joint OU endpoint/integral: statistical covariance at a deliberately large dt.
rng=np.random.default_rng(123);B=.1;tau=.7;dt=.4;M=200000
eta0=rng.normal(size=M)*B/np.sqrt(2*tau)
eta1,J=old._exact_ou_step_and_integral(eta0,dt,tau,B,rng)
assert abs(np.var(J)/free_variance(dt,B,tau)-1)<.012
assert abs(np.mean(eta1*J)/(B*B/2*(1-np.exp(-dt/tau)))-1)<.015
checks['OU_joint_increment_covariance']=True
# Damped linear mode continuous reference converges to stationary covariance.
c=build('smoke')[0];c.update(model='linear',phi0=0.,lam=1.,vac=0.,B0=.1,tau=1.)
r=continuous_reference(c,np.array([30.]))
assert np.isclose(r[1,-1],.1**2/(2*(1+1)),rtol=1e-6)
checks['damped_linear_stationary']=True
# Censored cases must not yield a claimed full mean/variance or unresolved quantile.
r=fpt_stats(np.array([1.,2.,3.,3.]),np.array([1,1,0,0],bool))
assert np.isnan(r['mean']) and np.isnan(r['q0.99']) and r['restricted_mean']==2.25
checks['censoring']=True
with tempfile.TemporaryDirectory() as td:
    root=Path(td);c=build('smoke')[1];c.update(samples=1000)
    simulate(c,root/'full',checkpoint_steps=20)
    simulate(c,root/'resumed',checkpoint_steps=20,stop_after=40)
    simulate(c,root/'resumed',checkpoint_steps=20)
    with (root/'full/result.pkl').open('rb') as f:a=pickle.load(f)
    with (root/'resumed/result.pkl').open('rb') as f:b=pickle.load(f)
    for name in ['x','lin','integ','source']:assert np.array_equal(a[name],b[name])
    checks['restart_bitwise_OU']=True
    altered=dict(c,B0=.02)
    try:simulate(altered,root/'full')
    except ValueError:checks['stale_config_rejected']=True
    else:raise AssertionError('Stale config accepted')
    c=build('smoke')[3];c.update(samples=100)
    simulate(c,root/'md_full');simulate(c,root/'md_resume',stop_after=40);simulate(c,root/'md_resume')
    with (root/'md_full/result.pkl').open('rb') as f:a=pickle.load(f)
    with (root/'md_resume/result.pkl').open('rb') as f:b=pickle.load(f)
    assert np.array_equal(a['x'],b['x']) and np.array_equal(a['source'],b['source'])
    checks['restart_bitwise_MD']=True
    c=build('smoke')[-1];c.update(B0=0.,phi0=END+.03,Nmax=.2)
    simulate(c,root/'fpt')
    z=np.load(root/'fpt/first_passage.npz');assert z['event'].all() and (z['time']<.2).all()
    c.update(phi0=5.5)
    simulate(c,root/'censored');z=np.load(root/'censored/first_passage.npz');assert not z['event'].any()
    checks['first_passage_event_and_censored_paths']=True
print(json.dumps(checks,indent=2))
