#!/usr/bin/env python3
"""Reanalysis of trusted v4/v5 results, without changing the stochastic engine.
Null bands are descriptive independent-sample bootstrap calibration, NOT p-values:
white/colored trajectories with the same seed may share noise. No bias subtraction.
"""
import argparse,json,pickle,hashlib,itertools
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.stats import beta,wasserstein_distance,t as student_t
from scipy.spatial.distance import jensenshannon
from analyze import write_csv
from model import coefficients,continuous_reference
from fpt_linear_reference import evaluate
from paper_figures import proxy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
EDGES=np.r_[-np.inf,np.linspace(-6,6,121),np.inf]

def distances(x,w):
    sd=w.std(ddof=1)
    if sd<=0:return np.nan,np.nan
    u=(x-w.mean())/sd;v=(w-w.mean())/sd
    return float(jensenshannon(np.histogram(u,EDGES)[0],np.histogram(v,EDGES)[0])),float(wasserstein_distance(x,w))

def cp_interval(k,n,alpha=.05):
    return (0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k)))

def bootstrap_null(w,n,repeats,rng):
    out=[]
    for _ in range(repeats):
        x=rng.choice(w,n,replace=True);y=rng.choice(w,n,replace=True)
        x=x-x.mean();y=y-y.mean()
        out.append(distances(x,y))
    return np.asarray(out)

def deterministic_euler(c):
    p=c['phi0'];h=c['dt']
    for k in range(round(c['Nmax']/h)):
        nxt=p+float(coefficients(p,c)[0])*h
        if nxt<=c['end']:return (k+(p-c['end'])/(p-nxt))*h
        p=nxt
    return np.nan

@lru_cache(None)
def fpt_reference(encoded):
    c=json.loads(encoded)
    return deterministic_euler(c),evaluate(c)

def records(roots):
    seen={}
    for root in map(Path,roots):
        for i,c in enumerate(json.loads((root/'manifest.json').read_text())):
            d=root/('job_%04d'%i)
            if not (d/'complete.json').exists():raise RuntimeError('Incomplete job: '+str(d))
            ident=json.dumps(c,sort_keys=True)
            if ident in seen:continue
            with (d/'result.pkl').open('rb') as f:s=pickle.load(f)
            seen[ident]=(c,s,d)
    return list(seen.values())

def matching(c,N):
    return tuple(c[k] for k in ['model','V0','beta','phi0','B0','dt','samples','lam','vac'])+(N,)

def analyze(roots,out,repeats=200):
    if repeats<20:raise ValueError('Use at least 20 null replicates')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rec=records(roots)
    whites={};fixed=[];fpts=[];linear=[];tails=[];nulls=[];cross=[]
    for c,s,d in rec:
        if c['mode']=='fixed':
            for time,snap in s['snapshots'].items():
                N=float(time);fixed.append((c,snap,N))
                if c['tau']==0:whites[(matching(c,N),c['seed'])]=(c,snap)
        elif c['kernel']=='ou':
            cc={k:v for k,v in c.items() if k not in ['seed','samples']}
            det,theory=fpt_reference(json.dumps(cc,sort_keys=True))
            event=np.isfinite(s['hit']);times=np.where(event,s['hit'],c['Nmax'])
            full=event.all();mean=float(times.mean()) if full else np.nan
            fpts.append(dict(group=c['group'],seed=c['seed'],tau=c['tau'],B0=c['B0'],dt=c['dt'],samples=c['samples'],events=int(event.sum()),censored=int((~event).sum()),T_deterministic_same_dt=det,T_continuous=theory['T_classical'],deterministic_dt_bias=det-theory['T_classical'],mean=mean,mean_minus_discrete_deterministic=mean-det,variance=float(times.var(ddof=1)) if full else np.nan,variance_linear=theory['variance_linear'],linear_ratio=theory['ratio_linear']))
    null_cache={};cross_seen=set()
    for c,snap,N in fixed:
        match=matching(c,N);ref=whites.get((match,c['seed']))
        if ref is None:continue
        wc,ws=ref
        label=dict(group=c['group'],B0=c['B0'],kernel=c['kernel'],tau=c['tau'],seed=c['seed'],dt=c['dt'],N=N)
        if c['kernel']=='ou':
            theory=continuous_reference(c,[N]);vw=float(np.var(ws['phi'],ddof=1));v=float(np.var(snap['phi'],ddof=1))
            predicted=float(theory[1,0]/theory[3,0])
            linear.append(dict(label,variance_ratio=v/vw,continuous_linear_ratio=predicted,residual_to_linear_theory=v/vw-predicted,paired_linear_ratio=np.var(snap['linear'],ddof=1)/np.var(ws['linear'],ddof=1),nonlinear_minus_paired_linear=(v/vw-np.var(snap['linear'],ddof=1)/np.var(ws['linear'],ddof=1))))
        if c['model']!='plateau':continue
        x=proxy(snap['phi'],snap['background'],c);w=proxy(ws['phi'],ws['background'],wc)
        cachekey=(match,c['seed'])
        if cachekey not in null_cache:
            entropy=int.from_bytes(hashlib.sha256(repr(cachekey).encode()).digest()[:8],'little')
            null_cache[cachekey]=bootstrap_null(w,len(x),repeats,np.random.default_rng(entropy))
        band=null_cache[cachekey];js,w1=distances(x,w)
        nulls.append(dict(label,samples=len(x),replicates=repeats,JS=js,JS_null_median=np.median(band[:,0]),JS_null_low=np.quantile(band[:,0],.025),JS_null_high=np.quantile(band[:,0],.975),W1=w1,W1_null_median=np.median(band[:,1]),W1_null_low=np.quantile(band[:,1],.025),W1_null_high=np.quantile(band[:,1],.975),calibration='independent empirical bootstrap; descriptive, not a significance test'))
        if match not in cross_seen:
            cross_seen.add(match)
            ww=[(seed,cs) for (key,seed),cs in whites.items() if key==match]
            for (sa,(ca,aa)),(sb,(cb,bb)) in itertools.combinations(ww,2):
                va=proxy(aa['phi'],aa['background'],ca);vb=proxy(bb['phi'],bb['background'],cb)
                for left,right,u,v in [(sa,sb,va,vb),(sb,sa,vb,va)]:
                    jj,dd=distances(u,v);cross.append(dict(group=c['group'],B0=c['B0'],dt=c['dt'],N=N,seed=left,white_seed=right,samples=len(u),JS=jj,W1=dd))
        sd=w.std(ddof=1)
        for q in [2,3,4]:
            k=int(np.sum(abs(x-w.mean())>q*sd));kw=int(np.sum(abs(w-w.mean())>q*sd));n=len(x);nw=len(w)
            lo,hi=cp_interval(k,n);wl,wh=cp_interval(kw,nw)
            # Bonferroni marginal intervals give a conservative ratio interval for a fixed threshold.
            l,h=cp_interval(k,n,.025);a,b=cp_interval(kw,nw,.025)
            tails.append(dict(label,q=q,samples=n,white_samples=nw,count=k,white_count=kw,probability=k/n,probability_low95=lo,probability_high95=hi,white_probability_low95=wl,white_probability_high95=wh,ratio=(k/n)/(kw/nw) if kw else np.nan,ratio_low95=l/b,ratio_high95=h/a if a else np.inf,threshold_estimated_from_white=True,low_counts=(min(k,kw)<20)))
    write_csv(out/'matched_null_per_seed.csv',nulls);write_csv(out/'independent_white_pairs.csv',cross);write_csv(out/'tail_intervals.csv',tails);write_csv(out/'linear_response_comparison.csv',linear);write_csv(out/'fpt_deterministic_reference.csv',fpts)
    summary=[]
    for group,tau,B0,dt,samples in sorted({(r['group'],r['tau'],r['B0'],r['dt'],r['samples']) for r in fpts}):
        rr=[r for r in fpts if (r['group'],r['tau'],r['B0'],r['dt'],r['samples'])==(group,tau,B0,dt,samples)]
        for metric in ['mean_minus_discrete_deterministic','variance']:
            a=np.array([r[metric] for r in rr]);valid=np.isfinite(a).all();se=a.std(ddof=1)/np.sqrt(len(a)) if valid and len(a)>1 else np.nan
            half=student_t.ppf(.975,len(a)-1)*se if len(a)>1 else np.nan
            summary.append(dict(group=group,tau=tau,B0=B0,dt=dt,samples=samples,metric=metric,n_seeds=len(a),mean=a.mean() if valid else np.nan,se=se,halfwidth95=half))
    write_csv(out/'fpt_seed_intervals.csv',summary)
    lookup={(r['group'],r['B0'],r['dt'],r['samples'],r['seed']):r for r in fpts if r['tau']==0}
    paired=[];convergence=[]
    for r in fpts:
        w=lookup.get((r['group'],r['B0'],r['dt'],r['samples'],r['seed']))
        if w and r['tau']>0:
            ratio=r['variance']/w['variance'] if w['variance']>0 else np.nan
            paired.append(dict(group=r['group'],B0=r['B0'],dt=r['dt'],samples=r['samples'],seed=r['seed'],tau=r['tau'],variance_ratio=ratio,linear_ratio=r['linear_ratio'],ratio_minus_linear=ratio-r['linear_ratio'],mean_shift=r['mean']-w['mean']))
        if r['group'].endswith('_dt_half'):
            for b in fpts:
                if b['group']==r['group'][:-8] and all(b[k]==r[k] for k in ['B0','samples','seed','tau']) and np.isclose(b['dt'],2*r['dt']):
                    convergence.append(dict(group=b['group'],seed=r['seed'],tau=r['tau'],samples=r['samples'],coarse_dt=b['dt'],fine_dt=r['dt'],raw_mean_change=r['mean']-b['mean'],corrected_mean_change=r['mean_minus_discrete_deterministic']-b['mean_minus_discrete_deterministic'],variance_change=r['variance']-b['variance'],note='Different discrete paths; not Brownian coupled'))
    write_csv(out/'fpt_ratio_residuals.csv',paired)
    ratio_summary=[]
    for key in sorted({(r['group'],r['B0'],r['dt'],r['samples'],r['tau']) for r in paired}):
        rr=[r for r in paired if (r['group'],r['B0'],r['dt'],r['samples'],r['tau'])==key]
        for metric in ['variance_ratio','ratio_minus_linear','mean_shift']:
            a=np.array([r[metric] for r in rr]);valid=np.isfinite(a).all()
            se=a.std(ddof=1)/np.sqrt(len(a)) if valid and len(a)>1 else np.nan
            half=student_t.ppf(.975,len(a)-1)*se if len(a)>1 else np.nan
            ratio_summary.append(dict(zip(['group','B0','dt','samples','tau'],key),metric=metric,n_seeds=len(a),mean=a.mean() if valid else np.nan,se=se,halfwidth95=half))
    write_csv(out/'fpt_ratio_seed_intervals.csv',ratio_summary)

    write_csv(out/'fpt_corrected_timestep_comparison.csv',convergence)

    selected=[r for r in nulls if r['group']=='baseline' and r['tau']>0 and r['N']==10.]
    if selected:
        fig,ax=plt.subplots(1,2,figsize=(11,4));idx=np.arange(len(selected))
        for a,m in zip(ax,['JS','W1']):
            a.vlines(idx,[r[m+'_null_low'] for r in selected],[r[m+'_null_high'] for r in selected],color='0.65',lw=5,label='Independent null: central 95%')
            a.scatter(idx,[r[m] for r in selected],s=22,zorder=3,label='Colored / white')
            a.set(xticks=idx,xticklabels=[r['kernel']+' / '+str(r['tau'])+' / '+str(r['seed']) for r in selected],ylabel=m,xlabel='kernel / tau / seed');a.tick_params(axis='x',rotation=90);a.legend(fontsize=7)
        fig.suptitle('N=10; nonlinear proxy; null bands are descriptive, not p-values');fig.tight_layout();fig.savefig(out/'Diagnostic_null_controls.png',dpi=160);fig.savefig(out/'Diagnostic_null_controls.pdf');plt.close(fig)
    (out/'diagnostics_status.json').write_text(json.dumps(dict(version='5.0',roots=[str(Path(r).resolve()) for r in roots],null_replicates=repeats,notes=['Same-seed colored/white runs can be dependent. Independent null bands do not calibrate their significance.','Bootstrap uses the empirical white distribution; it cannot reconstruct unobserved extreme tails.','Tail intervals condition on the fitted white threshold; threshold estimation uncertainty is not included.','FPT remains Euler plus interpolated crossings; substep excursions require timestep checks.','Fixed-N Nrem proxy is not full stochastic delta-N or a power spectrum.']),indent=2))
    print('v5 diagnostics:',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');p.add_argument('--out',required=True);p.add_argument('--null-replicates',type=int,default=200);a=p.parse_args();analyze(a.roots,a.out,a.null_replicates)
