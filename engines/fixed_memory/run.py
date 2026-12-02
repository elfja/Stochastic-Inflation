#!/usr/bin/env python3
"""Run one immutable case/seed. Atomic checkpoints include all RNG and memory states."""
import argparse, hashlib, json, os, pickle, platform, time
from pathlib import Path
import numpy as np
from model import coefficients, noise_setup, kick, END, audit

VERSION='4.0-review-diagnostics'

def atomic_pickle(path,obj):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f: pickle.dump(obj,f,protocol=4)
    os.replace(str(temp),str(path))

def code_hash():
    h=hashlib.sha256()
    for name in ['run.py','model.py','legacy_v3.py']:
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()

def simulate(c,out,checkpoint_steps=2000,stop_after=None):
    if c['mode'] not in ('fixed','fpt') or c['kernel'] not in ('ou','md') or c['model'] not in ('plateau','linear'):
        raise ValueError('Unsupported mode, kernel or model')
    if c['dt']<=0 or c['Nmax']<=0 or c['samples']<2 or c['tau']<0 or c['B0']<0 or c['V0']<=0:
        raise ValueError('Invalid numerical or physical parameter')
    if c['mode']=='fpt' and c['phi0']<=c['end']: raise ValueError('Initial field must be above absorbing boundary')
    for t in [c['Nmax']]+c['times']:
        if t<=0 or t>c['Nmax'] or not np.isclose(t/c['dt'],round(t/c['dt']),rtol=0,atol=1e-8):
            raise ValueError('Times must lie on integration grid within Nmax')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(json.dumps(c,sort_keys=True).encode()+code_hash().encode()).hexdigest()
    meta=out/'config.json'
    if meta.exists():
        if json.loads(meta.read_text())['fingerprint']!=fingerprint: raise ValueError('Output belongs to another configuration or code version; choose a new directory.')
    else:
        meta.write_text(json.dumps(dict(config=c,fingerprint=fingerprint,version=VERSION,python=platform.python_version(),numpy=np.__version__),indent=2))
    if (out/'complete.json').exists(): return 'already complete'
    seeds=np.random.SeedSequence(c['seed']).spawn(3)
    ri,rs,rv=[np.random.default_rng(x) for x in seeds]
    cp=out/'checkpoint.pkl'
    if cp.exists():
        with cp.open('rb') as f: s=pickle.load(f)  # Only trusted, locally produced checkpoints.
        if s['fingerprint']!=fingerprint: raise ValueError('Checkpoint mismatch')
        for rng,state in zip((ri,rs,rv),s['rng']): rng.bit_generator.state=state
        cascade=noise_setup(c,np.random.default_rng(0))[1] if c['kernel']=='md' and c['tau'] else None
    else:
        source,cascade=noise_setup(c,ri)
        s=dict(k=0,x=np.full(c['samples'],c['phi0']),p=c['phi0'],lin=np.zeros(c['samples']),
            integ=np.zeros(c['samples']),source=source,hit=np.full(c['samples'],np.nan),
            snapshots={},history=[],fingerprint=fingerprint)
    if cascade is not None:
        np.savez_compressed(out/'cascade_coefficients.npz',**{k:v for k,v in cascade.items() if v is not None})
    h=c['dt'];steps=int(round(c['Nmax']/h))
    snap_steps={int(round(t/h)):t for t in c['times']}
    stride=max(1,int(round(c['history_interval']/h)))
    begun=time.time()
    for k in range(s['k'],steps):
        alive=np.isnan(s['hit'])
        s['source'],inc=kick(s['source'],cascade,c,rs)
        # Draw full arrays even after absorption: seed streams remain reproducible.
        zv=rv.normal(size=c['samples'])
        xold=s['x'].copy()
        A,b,_=coefficients(xold[alive],c)
        s['x'][alive]+=A*h+b*np.sqrt(h)*zv[alive]+inc[alive]
        if not np.all(np.isfinite(s['x'])): raise FloatingPointError('Nonfinite field; reduce timestep or inspect regime.')
        if c['mode']=='fpt':
            new=alive & (s['x']<=c['end'])
            frac=(xold[new]-c['end'])/(xold[new]-s['x'][new])
            s['hit'][new]=(k+np.clip(frac,0,1))*h
            s['x'][new]=c['end']
        else:
            if c['model']=='plateau' and np.any(s['x']<=END):
                raise RuntimeError('Fixed-N ensemble crossed inflation end. Use fpt mode or shorten Nmax; do not interpret post-end PDFs.')
            ap,bp,der=coefficients(s['p'],c)
            s['lin']+=(der*s['lin'])*h+bp*np.sqrt(h)*zv+inc
            s['integ']+=inc
            # Same Euler background as nonlinear update, avoiding inconsistent subtraction.
            s['p']+=ap*h
        s['k']=k+1
        if (k+1)%stride==0 or k+1 in snap_steps or k+1==steps:
            if c['mode']=='fixed':
                s['history'].append([s['k']*h,s['p'],np.mean(s['x']),np.var(s['x'],ddof=1),np.var(s['lin'],ddof=1),np.var(s['integ'],ddof=1),0])
            else:
                s['history'].append([s['k']*h,np.nan,np.nan,np.nan,np.nan,np.nan,float(np.mean(np.isnan(s['hit'])))])
        if k+1 in snap_steps and c['mode']=='fixed':
            s['snapshots'][str(snap_steps[k+1])]=dict(phi=s['x'].copy(),linear=s['lin'].copy(),integrated=s['integ'].copy(),background=s['p'])
        if (k+1)%checkpoint_steps==0 or (stop_after and k+1==stop_after):
            s['rng']=[rng.bit_generator.state for rng in (ri,rs,rv)];atomic_pickle(cp,s)
            if stop_after and k+1==stop_after: return 'paused'
    s['rng']=[rng.bit_generator.state for rng in (ri,rs,rv)]
    atomic_pickle(out/'result.pkl',s)
    np.savetxt(out/'history.csv',s['history'],delimiter=',',header='N,phi_background,phi_mean,phi_variance,linear_variance,integrated_variance,survival',comments='')
    np.savetxt(out/'scale_audit.csv',audit(c),delimiter=',',header='phi,A,Aprime,Bvac,B0,abs_Aprime_tau,B0_over_Bvac,gauge_over_slowroll,Pzeta_white_local_estimate',comments='')
    if c['mode']=='fpt':
        np.savez_compressed(out/'first_passage.npz',time=np.where(np.isnan(s['hit']),c['Nmax'],s['hit']),event=np.isfinite(s['hit']),phi_final=s['x'],source_final=s['source'])
    (out/'complete.json').write_text(json.dumps(dict(fingerprint=fingerprint,wall_seconds_this_invocation=time.time()-begun,censored=int(np.isnan(s['hit']).sum()) if c['mode']=='fpt' else None),indent=2))
    if cp.exists(): cp.unlink()
    return 'complete'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--index',required=True,type=int);p.add_argument('--out',required=True)
    a=p.parse_args();jobs=json.loads(Path(a.manifest).read_text());c=jobs[a.index]
    print(simulate(c,Path(a.out)/('job_%04d'%a.index)),flush=True)
if __name__=='__main__': main()
