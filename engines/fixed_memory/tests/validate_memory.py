#!/usr/bin/env python3
"""Numerical checks independent of production campaigns; exits nonzero on failure."""
import sys,tempfile,pickle,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.special import erf
from memory_model import transition,linear_variance,background_reference
from run_memory import simulate
from analyze_memory import summary

base=dict(model='linear',mode='fixed',lam=1.,vac=.2,B0=1.,phi0=1.,end=0.,V0=1e-10,beta=5.,initial='stationary',tau=1.,dt=.01,Nmax=1.,samples=20000,seed=12345,history_interval=.1,times=[1.],joint_samples=100)
results={}
# Exact semigroup property of Gaussian transition (independent of sampling).
c=base;F,L=transition(c);F2,L2=transition(c,.02)
results['semigroup_error']=float(max(np.max(abs(F2-F@F)),np.max(abs(L2@L2.T-(F@L@L.T@F.T+L@L.T)))))
assert results['semigroup_error']<1e-12
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 simulate(base,root/'full');simulate(base,root/'restart',stop_after=43);simulate(base,root/'restart')
 def read(p):
  with p.open('rb') as f:return pickle.load(f)
 a=read(root/'full/result.pkl');b=read(root/'restart/result.pkl')
 assert np.array_equal(a['x'],b['x']) and np.array_equal(a['eta'],b['eta'])
 results['restart_bitwise']=True
 var=float(np.var(a['x'],ddof=1));theory=linear_variance(base,1.)
 results['variance_relative_error']=abs(var/theory-1);assert results['variance_relative_error']<.04
 # White OU exact absorbing-zero survival: S(t)=erf(x0 sqrt(lam)/(sigma sqrt(exp(2 lam t)-1))).
 c=dict(base,mode='fpt',tau=0.,dt=.001,Nmax=1.,samples=12000)
 simulate(c,root/'white');a=read(root/'white/result.pkl');surv=float(np.isnan(a['hit']).mean())
 truth=float(erf(c['phi0']*np.sqrt(c['lam'])/np.sqrt((c['vac']**2+c['B0']**2)*np.expm1(2*c['lam']))))
 results['white_FPT_survival_error']=surv-truth;assert abs(surv-truth)<.025
 c=dict(c,dt=.00025)
 simulate(c,root/'white_fine');a=read(root/'white_fine/result.pkl');surv_fine=float(np.isnan(a['hit']).mean())
 results['white_FPT_survival_error_fine']=surv_fine-truth
 assert abs(surv_fine-truth)<.02
 # Restart must preserve absorption times as well as stochastic state.
 c=dict(base,mode='fpt',samples=512)
 simulate(c,root/'f1');simulate(c,root/'f2',stop_after=43);simulate(c,root/'f2')
 a=read(root/'f1/result.pkl');b=read(root/'f2/result.pkl')
 assert np.array_equal(a['hit'],b['hit'],equal_nan=True) and np.array_equal(a['eta_hit'],b['eta_hit'],equal_nan=True)
 results['fpt_restart_bitwise']=True
s=summary(np.array([1.,2.,3.,3.]),np.array([1,1,0,0],bool),3.)
assert s['rmst']==2.25 and np.isnan(s['mean_T']) and np.isnan(s['q0.9']) and s['q0.5']==2
results['censoring_checked']=True
c=dict(base,model='plateau',phi0=5.5,target_tau=1.)
T,alpha,sol=background_reference(c)
assert 62<T<63 and 0<alpha<1
results['plateau_Tdet']=T;results['plateau_match_alpha_tau1']=alpha
c['target_tau']=.001
T,alpha,sol=background_reference(c);assert abs(alpha-1)<.001
results['white_limit_match_alpha']=alpha
print(json.dumps(results,indent=2))
