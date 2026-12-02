#!/usr/bin/env python3
"""Per-seed comparisons; seed scatter / sqrt(K) is reported as standard error.
Trusted local pickle results only. Fixed-N zeta is a LINEAR PROXY, not stochastic delta-N.
"""
import argparse,csv,json,pickle
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import norm, beta, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import free_variance,coefficients,continuous_reference,audit
import legacy_v3 as old

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def gaussian_js(s):
    def f(x):
        p=norm.pdf(x);q=norm.pdf(x,scale=s);m=(p+q)/2
        if m==0:return 0.
        return .5*((p*np.log(p/m) if p>0 else 0)+(q*np.log(q/m) if q>0 else 0))
    return np.sqrt(max(0,quad(f,-12*max(1,s),12*max(1,s),epsabs=1e-10)[0]))

def summarize(rows,keys,metrics):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key,rs in groups.items():
        row=dict(zip(keys,key));row['n_seeds']=len(rs)
        for metric in metrics:
            arr=np.array([r.get(metric,np.nan) for r in rs],float)
            valid=arr[np.isfinite(arr)]
            row[metric+'_mean']=float(valid.mean()) if len(valid) else np.nan
            row[metric+'_se']=float(valid.std(ddof=1)/np.sqrt(len(valid))) if len(valid)>1 else np.nan
            row[metric+'_n_valid']=len(valid)
        out.append(row)
    return out

def fpt_stats(t,event):
    n=len(t);hits=np.sort(t[event]);observed=len(hits)
    # All censoring is administrative at common Nmax; no artificial terminal events.
    row=dict(events=observed,censored=n-observed,survival_at_Nmax=1-observed/n,
             restricted_mean=float(np.mean(t)),mean=float(np.mean(t)) if observed==n else np.nan,
             variance=float(np.var(t,ddof=1)) if observed==n else np.nan)
    for q in [.5,.95,.99]:
        rank=int(np.ceil(q*n))-1
        row['q'+str(q)]=float(hits[rank]) if rank<observed else np.nan
    return row

def analyze(root,allow_incomplete=False):
    root=Path(root);dest=root/'analysis';dest.mkdir(exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text());records=[];missing=[]
    for i,c in enumerate(manifest):
        d=root/('job_%04d'%i)
        if not (d/'complete.json').exists():missing.append(i);continue
        with (d/'result.pkl').open('rb') as f:s=pickle.load(f)
        records.append((c,s,d))
    (dest/'coverage.json').write_text(json.dumps(dict(expected=len(manifest),completed=len(records),missing=missing),indent=2))
    if missing and not allow_incomplete:raise RuntimeError('Incomplete campaign; see analysis/coverage.json. Use --allow-incomplete explicitly.')
    refs={(c['group'],c['seed']):(c,s) for c,s,_ in records if c['tau']==0}
    rows=[];tails=[];fpts=[];histories=[];kernelrows=[];scales=[]
    plotted=set()
    for c,s,d in records:
        label=dict(group=c['group'],kernel=c['kernel'],tau=c['tau'],seed=c['seed'],dt=c['dt'],samples=c['samples'])
        for ar in audit(c,np.array([c['phi0']])):
            scales.append(dict(label,**dict(zip(['phi','A','Aprime','Bvac','B0','abs_Aprime_tau','B0_over_Bvac','gauge_over_slowroll','Pzeta_white_local_estimate'],ar))))
        if c['mode']=='fpt':
            e=np.isfinite(s['hit']);t=np.where(e,s['hit'],c['Nmax'])
            fpts.append(dict(label,**fpt_stats(t,e)))
            if c['seed']==manifest[0]['seed']:
                ts=np.r_[0,np.sort(t[e]),c['Nmax']];surv=np.r_[1,1-np.arange(1,e.sum()+1)/len(t),1-e.mean()]
                plt.figure();plt.step(ts,surv,where='post');plt.xlabel('N');plt.ylabel('Survival probability');plt.title(c['group']+' '+c['kernel']+' tau='+str(c['tau']));plt.tight_layout();plt.savefig(dest/(d.name+'_survival.png'));plt.close()
            continue
        if (c['group'],c['seed']) not in refs:continue
        wc,ws=refs[c['group'],c['seed']]
        h=np.array(s['history']);t=h[:,0];binit=float(coefficients(c['phi0'],c)[1])
        linref=continuous_reference(c,t)[1] if c['kernel']=='ou' else np.full(len(t),np.nan)
        free=free_variance(t,c['B0'],c['tau'],c['kernel'])+binit*binit*t
        for j in range(len(t)):
            histories.append(dict(label,N=t[j],variance=h[j,3],linear_variance=h[j,4],free_variance=free[j],ou_linear_theory=linref[j],variance_rate=np.gradient(h[:,3],t)[j],free_rate=np.gradient(free,t)[j]))
        if c['kernel']=='md':
            cas=old.build_mahbub_de_discrete_cascade(2/c['tau'],c['B0'],c['dt'])
            lags=np.linspace(0,8*c['tau'],161);cov=old.mahbub_de_cascade_covariance(lags,cas);target=old.mahbub_de_covariance(lags,2/c['tau'],c['B0'])
            for lag,cv,tv in zip(lags,cov,target):kernelrows.append(dict(label,lag=lag,cascade_covariance=cv,target_covariance=tv))
        for key,snap in s['snapshots'].items():
            N=float(key);w=ws['snapshots'][key];x=snap['phi'];y=w['phi'];mu=y.mean();sigma=y.std(ddof=1)
            if sigma<=0:continue
            xn=(x-mu)/sigma;yn=(y-mu)/sigma
            vr=np.var(x,ddof=1)/np.var(y,ddof=1)
            pred=(free_variance(N,c['B0'],c['tau'],c['kernel'])+binit*binit*N)/((c['B0']**2+binit*binit)*N)
            sp=np.sqrt(pred)
            # Overflow bins retain the entire probability mass.
            edges=np.r_[-np.inf,np.linspace(-6,6,121),np.inf]
            px=np.histogram(xn,edges)[0];py=np.histogram(yn,edges)[0]
            js=float(jensenshannon(px,py))
            ratio=np.quantile(abs(xn),.99)/np.quantile(abs(yn),.99)
            linratio=np.var(snap['linear'],ddof=1)/np.var(w['linear'],ddof=1)
            row=dict(label,N=N,var_ratio=vr,baseline_ratio=float(pred),var_ratio_residual=vr-pred,
                linear_ratio=linratio,nonlinear_minus_linear=vr-linratio,quantile_ratio=ratio,quantile_baseline=sp,
                JS=js,JS_baseline=gaussian_js(sp),W1=wasserstein_distance(x,y),
                W1_baseline=np.sqrt(2/np.pi)*np.sqrt((c['B0']**2+binit*binit)*N)*abs(1-sp),
                mean_shift_sigma=float((x.mean()-mu)/sigma),
                zeta_proxy_std=float(x.std(ddof=1)/abs(coefficients(snap['background'],c)[0])) if c['model']=='plateau' else np.nan)
            rows.append(row)
            for q in [2,3,4]:
                k=int(np.sum(abs(xn)>q));kw=int(np.sum(abs(yn)>q));n=len(x);nw=len(y)
                upper=1-.05**(1/n) if k==0 else beta.ppf(.95,k+1,n-k) if k<n else 1.
                tails.append(dict(label,N=N,q=q,count=k,white_count=kw,probability=k/n,upper95=upper,
                    probability_se=np.sqrt(k/n*(1-k/n)/n),
                    ratio=(k/n)/(kw/nw) if kw else np.nan,
                    ratio_upper95=upper/(kw/nw) if kw else np.nan,
                    ratio_baseline=norm.sf(q/sp)/norm.sf(q),zero_count_upper_limit=(k==0)))
            tag=(c['group'],c['kernel'],c['tau'])
            if tag not in plotted:
                plotted.add(tag)
                fig,ax=plt.subplots(1,2,figsize=(10,4))
                ax[0].plot(t,h[:,3],label='nonlinear MC');ax[0].plot(t,h[:,4],label='linear MC');ax[0].plot(t,free,'--',label='free integral')
                if c['kernel']=='ou':ax[0].plot(t,linref,':',label='linear OU theory')
                ax[0].set(xlabel='N',ylabel='Field variance');ax[0].legend(fontsize=8)
                grid=np.linspace(-4,4,301);ax[1].hist(xn,bins=60,density=True,alpha=.35,label='MC at N='+str(N));ax[1].plot(grid,norm.pdf(grid,scale=sp),label='free Gaussian baseline');ax[1].plot(grid,norm.pdf(grid),'--',label='white Gaussian');ax[1].set(xlabel='(phi - white mean) / white std',ylabel='PDF');ax[1].legend(fontsize=7)
                fig.suptitle(c['group']+' '+c['kernel']+' tau='+str(c['tau']));fig.tight_layout();fig.savefig(dest/(d.name+'_baseline.png'),dpi=150);plt.close(fig)
    write_csv(dest/'metrics_per_seed.csv',rows);write_csv(dest/'tails_per_seed.csv',tails);write_csv(dest/'fpt_per_seed.csv',fpts);write_csv(dest/'variance_history.csv',histories);write_csv(dest/'kernel_validation.csv',kernelrows);write_csv(dest/'scale_audit_initial.csv',scales)
    write_csv(dest/'metrics_summary.csv',summarize(rows,['group','kernel','tau','N'],['var_ratio','var_ratio_residual','nonlinear_minus_linear','quantile_ratio','JS','W1']))
    fsummary=summarize(fpts,['group','kernel','tau'],['mean','variance','restricted_mean','survival_at_Nmax','q0.5','q0.95','q0.99'])
    for row in fsummary:
        for key in ['mean','variance','q0.5','q0.95','q0.99']:
            if row[key+'_n_valid']<row['n_seeds']:
                row[key+'_mean']=np.nan;row[key+'_se']=np.nan
    write_csv(dest/'fpt_summary.csv',fsummary)
    fwhite={(r['group'],r['seed']):r for r in fpts if r['tau']==0}
    differences=[]
    for r in fpts:
        w=fwhite.get((r['group'],r['seed']))
        if w is not None:
            differences.append(dict(group=r['group'],kernel=r['kernel'],tau=r['tau'],seed=r['seed'],
                mean_shift=r['mean']-w['mean'],restricted_mean_shift=r['restricted_mean']-w['restricted_mean'],
                variance_ratio=r['variance']/w['variance'] if w['variance']>0 else np.nan,
                censored=r['censored'],white_censored=w['censored']))
    write_csv(dest/'fpt_vs_white.csv',differences)
    # Empirical JS is biased upwards; only compare against seed error AND white/white floor.
    floors=[]
    for c,s,_ in records:
        if c['tau']==0 and c['mode']=='fixed':
            for key,snap in s['snapshots'].items():
                x=snap['phi'];u,v=np.array_split(x,2);edges=np.r_[-np.inf,np.linspace(x.mean()-6*x.std(),x.mean()+6*x.std(),121),np.inf]
                floors.append(dict(group=c['group'],seed=c['seed'],N=float(key),JS_half_sample_floor=jensenshannon(np.histogram(u,edges)[0],np.histogram(v,edges)[0])))
    write_csv(dest/'JS_sampling_floor.csv',floors)
    # Residual uncertainty uses independent seeds, not a Gaussian error assumption.
    summ=summarize(rows,['group','kernel','tau','N'],['var_ratio_residual'])
    panels=defaultdict(list)
    for r in summ: panels[(r['group'],r['N'])].append(r)
    for (group,N),rr in panels.items():
        fig,ax=plt.subplots(figsize=(6,4))
        for kernel in ['ou','md']:
            rrs=sorted([r for r in rr if r['kernel']==kernel],key=lambda r:r['tau'])
            if not rrs:continue
            means=[r['var_ratio_residual_mean'] for r in rrs]
            errs=[r['var_ratio_residual_se'] for r in rrs]
            ax.errorbar([r['tau'] for r in rrs],means,yerr=errs if np.all(np.isfinite(errs)) else None,fmt='o-',label=kernel)
        ax.axhline(0,color='black',lw=.8);ax.set(xlabel='Correlation time',ylabel='Variance ratio minus free baseline',title=group+' N='+str(N));ax.legend();fig.tight_layout();fig.savefig(dest/(group+'_N'+str(N)+'_residual.png'),dpi=150);plt.close(fig)
    # Zero event counts are upper-limit arrows; never plot them as measured zero ratios.
    tailgroups=defaultdict(list)
    for r in tails:
        if r['seed']==manifest[0]['seed']:tailgroups[(r['group'],r['N'],r['q'])].append(r)
    for (group,N,q),rr in tailgroups.items():
        fig,ax=plt.subplots(figsize=(6,4))
        for r in rr:
            if r['white_count']==0:continue
            y=r['ratio_upper95'] if r['zero_count_upper_limit'] else r['ratio']
            if y<=0:continue
            ax.errorbar(r['tau'],y,yerr=y*.3 if r['zero_count_upper_limit'] else None,uplims=r['zero_count_upper_limit'],fmt='s' if r['kernel']=='md' else 'o',color='C1' if r['kernel']=='md' else 'C0')
            ax.scatter(r['tau'],r['ratio_baseline'],marker='x',color='black')
        ax.set(yscale='log',xlabel='Correlation time',ylabel='Tail probability / white reference',title=group+' N='+str(N)+' q='+str(q)+' (first seed)');fig.tight_layout();fig.savefig(dest/(group+'_N'+str(N)+'_q'+str(q)+'_tail.png'),dpi=150);plt.close(fig)
    convergence=[]
    lookup={(r['group'],r['seed'],r['kernel'],r['tau'],r['N']):r for r in rows}
    for r in rows:
        if r['group'].endswith('_dt_half'):
            key=(r['group'][:-8],r['seed'],r['kernel'],r['tau'],r['N'])
            if key in lookup:
                base=lookup[key]
                convergence.append(dict(group=key[0],seed=r['seed'],kernel=r['kernel'],tau=r['tau'],N=r['N'],coarse_dt=base['dt'],fine_dt=r['dt'],var_ratio_change=r['var_ratio']-base['var_ratio'],note='Different discrete paths; use seed scatter, not pathwise convergence'))
    write_csv(dest/'timestep_comparison.csv',convergence)
    flookup={(r['group'],r['seed'],r['kernel'],r['tau']):r for r in fpts}
    fc=[]
    for r in fpts:
        if r['group'].endswith('_dt_half'):
            key=(r['group'][:-8],r['seed'],r['kernel'],r['tau'])
            if key in flookup:
                b=flookup[key];fc.append(dict(group=key[0],seed=r['seed'],tau=r['tau'],mean_change=r['mean']-b['mean'],variance_change=r['variance']-b['variance'],restricted_mean_change=r['restricted_mean']-b['restricted_mean']))
    write_csv(dest/'fpt_timestep_comparison.csv',fc)
    print('Analysis written to',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--allow-incomplete',action='store_true');a=p.parse_args();analyze(a.root,a.allow_incomplete)
