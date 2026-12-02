#!/usr/bin/env python3
"""v6 A/B runner. Trusted local checkpoints only. Administrative right censoring."""
import argparse,hashlib,json,pickle,platform,time
from pathlib import Path
import numpy as np
from model import coefficients
from legacy_v3 import _exact_ou_step_and_integral
from memory_model import transition,linear_variance
from run import atomic_pickle

FILES=['run_memory.py','memory_model.py','model.py','legacy_v3.py','run.py']
def digest():
    return hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes() for f in FILES)).hexdigest()

def simulate(c,out,stop_after=None):
    if c['model'] not in ['linear','plateau'] or c['mode'] not in ['fixed','fpt']:raise ValueError('Invalid model/mode')
    if c['initial'] not in ['stationary','zero'] or c['tau']<0 or c['dt']<=0 or c['samples']<2 or c['B0']<0:raise ValueError('Invalid configuration')
    if c['model']=='linear' and (c['lam']<=0 or c['vac']<0):raise ValueError('Linear benchmark requires lam>0 and vac>=0')
    if c['Nmax']<=0:raise ValueError('Nmax must be positive')
    for t in c['times']:
        if t<=0 or t>c['Nmax'] or not np.isclose(t/c['dt'],round(t/c['dt']),rtol=0,atol=1e-7):raise ValueError('Snapshot times must lie on grid within horizon')
    steps=round(c['Nmax']/c['dt'])
    if not np.isclose(steps*c['dt'],c['Nmax']):raise ValueError('Nmax off grid')
    if c['mode']=='fpt' and c['phi0']<=c['end']:raise ValueError('Initial point must exceed boundary')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256((json.dumps(c,sort_keys=True)+digest()).encode()).hexdigest()
    meta=dict(config=c,fingerprint=fingerprint,version='6.0-memory-fpt',python=platform.python_version(),numpy=np.__version__)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())['fingerprint']!=fingerprint:raise ValueError('Configuration/code changed: use new output directory')
    else:(out/'config.json').write_text(json.dumps(meta,indent=2))
    if (out/'complete.json').exists():return 'already complete'
    ri,rs,rv=[np.random.default_rng(s) for s in np.random.SeedSequence(c['seed']).spawn(3)]
    cp=out/'checkpoint.pkl';n=c['samples'];h=c['dt'];tau=c['tau']
    if cp.exists():
        with cp.open('rb') as f:s=pickle.load(f)
        if s['fingerprint']!=fingerprint:raise ValueError('Checkpoint mismatch')
        for rng,state in zip([ri,rs,rv],s['rng']):rng.bit_generator.state=state
    else:
        eta=ri.normal(size=n)*c['B0']/np.sqrt(2*tau) if tau and c['initial']=='stationary' else np.zeros(n)
        s=dict(k=0,x=np.full(n,float(c['phi0'])),eta=eta,hit=np.full(n,np.nan),eta_hit=np.full(n,np.nan),
               history=[],snapshots={},fingerprint=fingerprint)
    F,L=transition(c) if c['model']=='linear' else (None,None)
    stride=max(1,round(c['history_interval']/h));snap={round(t/h) for t in c['times']}
    started=time.time()
    for k in range(s['k'],steps):
        alive=np.isnan(s['hit']);old=s['x'].copy();eta_old=s['eta'].copy()
        if c['model']=='linear':
            if tau:
                z=np.vstack([rv.normal(size=n),rs.normal(size=n)])
                y=F@np.vstack([old,s['eta']])+L@z
                s['x'][alive]=y[0,alive];s['eta']=y[1]
            else:
                s['x'][alive]=(F[0,0]*old+L[0,0]*rv.normal(size=n))[alive]
        else:
            if tau:s['eta'],inc=_exact_ou_step_and_integral(s['eta'],h,tau,c['B0'],rs)
            else:inc=c['B0']*np.sqrt(h)*rs.normal(size=n)
            A,b,_=coefficients(old[alive],c)
            z=rv.normal(size=n)
            s['x'][alive]+=A*h+b*np.sqrt(h)*z[alive]+inc[alive]
        if not np.all(np.isfinite(s['x'])):raise FloatingPointError('Nonfinite field')
        if c['mode']=='fpt':
            new=alive & (s['x']<=c['end'])
            frac=(old[new]-c['end'])/(old[new]-s['x'][new])
            s['hit'][new]=(k+frac)*h
            if tau:s['eta_hit'][new]=eta_old[new]+frac*(s['eta'][new]-eta_old[new])
            s['x'][new]=c['end']
        s['k']=k+1
        if (k+1)%stride==0 or k+1==steps:
            live=np.isnan(s['hit']);xx=s['x'][live];ee=s['eta'][live]
            v=float(np.var(xx,ddof=1)) if len(xx)>1 else np.nan
            theory=linear_variance(c,(k+1)*h) if c['model']=='linear' and c['mode']=='fixed' else np.nan
            s['history'].append([(k+1)*h,float(live.mean()),len(xx),float(xx.mean()) if len(xx) else np.nan,v,
                                 float(ee.mean()) if len(ee) and tau else np.nan,theory])
        if k+1 in snap:
            ids=np.flatnonzero(np.isnan(s['hit']))[:c.get('joint_samples',1024)]
            s['snapshots'][str((k+1)*h)]=dict(index=ids,phi=s['x'][ids].copy(),eta=s['eta'][ids].copy(),survivors=int(np.isnan(s['hit']).sum()))
        if (k+1)%2000==0 or (stop_after and k+1==stop_after):
            s['rng']=[r.bit_generator.state for r in [ri,rs,rv]];atomic_pickle(cp,s)
            if stop_after and k+1==stop_after:return 'paused'
    s['rng']=[r.bit_generator.state for r in [ri,rs,rv]];atomic_pickle(out/'result.pkl',s)
    np.savetxt(out/'history.csv',s['history'],delimiter=',',header='N,survival,n_survivors,phi_mean_survivors,phi_variance_survivors,eta_mean_survivors,unabsorbed_exact_variance',comments='')
    if c['mode']=='fpt':
        np.savez_compressed(out/'first_passage.npz',time=np.where(np.isnan(s['hit']),c['Nmax'],s['hit']),event=np.isfinite(s['hit']),eta_hit=s['eta_hit'])
    (out/'complete.json').write_text(json.dumps(dict(fingerprint=fingerprint,censored=int(np.isnan(s['hit']).sum()) if c['mode']=='fpt' else None,seconds_this_invocation=time.time()-started),indent=2))
    if cp.exists():cp.unlink()
    return 'complete'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(simulate(json.loads(Path(a.manifest).read_text())[a.index],Path(a.out)/('job_%04d'%a.index)))
