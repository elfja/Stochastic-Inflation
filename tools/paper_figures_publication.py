#!/usr/bin/env python3
"""Publication replot of v5/v6 Figures 2--4 and 6--7 from saved result pickles.
Optional Figure 5 comes only from a separate pooled tail CSV. No simulations.
Nonlinear deterministic Nrem proxy, per-seed centering, NOT first-passage zeta.
Dotted curves are frozen-drift Gaussian reference approximations.
"""
import argparse,json,pickle,csv,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import norm, beta, wasserstein_distance
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import jensenshannon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Reuse the existing campaign modules without editing their hashed source files.
source_dir=Path.cwd() if (Path.cwd()/'model.py').is_file() else Path(__file__).resolve().parent
if not (source_dir/'model.py').is_file():
    raise RuntimeError('Run this script from the existing stoch_revision_v5 or v6 code directory (containing model.py and analyze.py).')
sys.path.insert(0,str(source_dir))
# The legacy module evaluates np.trapz as a getattr default at import time.
# NumPy >=2.3 removed that name; use the identical trapezoidal-rule API.
if not hasattr(np,'trapz') and hasattr(np,'trapezoid'):
    np.trapz=np.trapezoid
from model import coefficients,free_variance
from analyze import gaussian_js
from replot_paper_statistics import configure_style, plot_pooled_figure5
from plot_inputs import load_manifest
TIMES=[2.,6.,10.];TAUS=[0,.05,.1,.2,.5,1.]

def key(c):
    return (c['B0'],c['kernel'],c['tau'],c['seed'])

def load(roots):
    data={}; configs=[]
    manifests=[load_manifest(root,'fixed') for root in roots]
    for root,manifest in manifests:
        for i,c in enumerate(manifest):
            if c['group']=='baseline': configs.append(c)
    if not configs:raise ValueError('No baseline configurations in the supplied fixed-N manifests')
    base=configs[0];data={}
    for root,manifest in manifests:
        for i,c in enumerate(manifest):
            if c['mode']!='fixed' or c['model']!='plateau':continue
            if any(c[k]!=base[k] for k in ['V0','beta','phi0','dt','samples']):continue
            if c['times']!=TIMES:continue
            d=root/('job_%04d'%i)
            if not (d/'complete.json').exists():continue
            with (d/'result.pkl').open('rb') as f:r=pickle.load(f)
            if key(c) in data:continue
            data[key(c)]=(c,r)
    return base,data

def proxy(x,p,c):
    # Direct 16-point quadrature avoids interpolation clipping/subtractive loss.
    nodes,weights=leggauss(16);dx=x-p;mid=(x+p)/2;z=np.zeros_like(x)
    for n,w in zip(nodes,weights):
        A=coefficients(mid+dx*n/2,c)[0]
        if np.any(A>=0):raise ValueError('Nrem proxy requires negative drift')
        z+=w/(-A)
    z*=dx/2
    return z-z.mean()

def make(roots,out,pooled_tail_csv=None,dpi=300):
    configure_style()
    base,data=load(roots);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    seeds=sorted({k[3] for k in data if k[:3]==(.01,'ou',0)})
    if not seeds:raise ValueError('No completed white baseline')
    required=[(.01,'ou',t,s) for t in TAUS for s in seeds]+[(b,'ou',t,s) for b in [.005,.02] for t in [0,.2,1] for s in seeds]+[(.01,'md',t,s) for t in [.2,1] for s in seeds]
    missing=[list(k) for k in required if k not in data]
    status=dict(complete=not missing,missing_cases=missing,roots=[str(Path(r).resolve()) for r in roots],seeds=seeds,proxy='mean-centered nonlinear deterministic Nrem integral',baseline='frozen-coefficient Gaussian, linearized proxy',histogram_bins=120,plot_smoothing_bins=1.,error_bars='SE across seeds; unavailable for a single seed')
    status['figure5_source']=str(Path(pooled_tail_csv).resolve()) if pooled_tail_csv else None
    status['figure5_policy']='separate pooled table only; legacy per-seed tail-ratio figure omitted'
    (out/'figure_status.json').write_text(json.dumps(status,indent=2))
    cache={};rows=[]
    def vals(b,k,t,N,quantity='zeta'):
        kk=(b,k,t,N,quantity)
        if kk not in cache:
            a={}
            for seed in seeds:
                if (b,k,t,seed) not in data:continue
                c,r=data[b,k,t,seed];snap=r['snapshots'].get(str(N))
                if snap is None:continue
                a[seed]=snap['phi'] if quantity=='phi' else proxy(snap['phi'],snap['background'],c)
            cache[kk]=a
        return cache[kk]
    def joined(*args):
        v=vals(*args);return np.concatenate(list(v.values())) if v else None
    def save(fig,n):
        if missing:
            fig.suptitle('INCOMPLETE: see figure_status.json',fontsize=9)
            fig.tight_layout(rect=[0,0,1,.96])
        else:
            fig.tight_layout(pad=1.0)
        fig.savefig(out/('Figure%d.png'%n),dpi=dpi,bbox_inches='tight')
        fig.savefig(out/('Figure%d.pdf'%n),bbox_inches='tight');plt.close(fig)
    def pred(b,k,t,N):
        bv=float(coefficients(base['phi0'],base)[1]);return np.sqrt((free_variance(N,b,t,k)+bv*bv*N)/((b*b+bv*bv)*N))
    def hist(x,edges):return np.histogram(x,edges,density=True)[0]
    fig,ax=plt.subplots(3,2,figsize=(7.2,8.0))
    for i,N in enumerate(TIMES):
        for j,q in enumerate(['phi','zeta']):
            w=joined(.01,'ou',0,N,q)
            if w is None:continue
            mu=w.mean();sd=w.std(ddof=1);edges=np.linspace(mu-5*sd,mu+5*sd,121);xx=(edges[:-1]+edges[1:])/2
            for t in [0,.2,1]:
                x=joined(.01,'ou',t,N,q)
                if x is None:continue
                line,=ax[i,j].plot(xx,gaussian_filter1d(hist(x,edges),1),label=r'$\tau_c=%g$'%t)
                sp=pred(.01,'ou',t,N);ax[i,j].plot(xx,norm.pdf(xx,mu,sd*sp),':',color=line.get_color(),alpha=.7)
            ax[i,j].set(xlabel=r'$\phi$' if q=='phi' else r'$\zeta$ proxy',ylabel=r'$P(\phi;N)$' if q=='phi' else r'$P(\zeta;N)$',title=r'(%s) $N=%g$'%(chr(97+i*2+j),N));ax[i,j].legend(fontsize=8)
    save(fig,2)
    fig,ax=plt.subplots(3,1,figsize=(7.2,8.1))
    for i,N in enumerate(TIMES):
        w=joined(.01,'ou',0,N);mu=w.mean();sd=w.std(ddof=1);edges=np.linspace(mu-5*sd,mu+5*sd,121);xx=(edges[:-1]+edges[1:])/2
        for t in [.05,.2,1]:
            x=joined(.01,'ou',t,N)
            if x is None:continue
            line,=ax[i].plot(xx,gaussian_filter1d(hist(x,edges)-hist(w,edges),1),label=r'$\tau_c=%g$'%t)
            sp=pred(.01,'ou',t,N);ax[i].plot(xx,norm.pdf(xx,mu,sd*sp)-norm.pdf(xx,mu,sd),':',color=line.get_color())
        ax[i].axhline(0,color='grey');ax[i].set(xlabel=r'$\zeta$ proxy',ylabel=r'$\Delta P_\zeta$',title=r'(%s) $N=%g$'%(chr(97+i),N));ax[i].legend(fontsize=8)
    save(fig,3)
    fig,ax=plt.subplots(3,1,figsize=(7.2,8.1));threshold=np.linspace(0,5,101)
    for i,N in enumerate(TIMES):
        w=joined(.01,'ou',0,N);mu=w.mean();sd=w.std(ddof=1)
        for t in TAUS:
            x=joined(.01,'ou',t,N)
            if x is None:continue
            u=np.sort(abs((x-mu)/sd));p=(len(u)-np.searchsorted(u,threshold,side='right'))/len(u);p[p==0]=np.nan
            line,=ax[i].semilogy(threshold,p,label=r'$\tau_c=%g$'%t);ax[i].semilogy(threshold,2*norm.sf(threshold/pred(.01,'ou',t,N)),':',color=line.get_color())
        ax[i].set(xlabel=r'White-reference threshold $x$',ylabel=r'$P(|\nu_0|>x)$',ylim=(1e-6,1.1),title=r'(%s) $N=%g$'%(chr(97+i),N));ax[i].legend(fontsize=7,ncol=3)
    save(fig,4)
    def metrics(b,k,t,N):
        result=[]
        for seed,x in vals(b,k,t,N).items():
            w=vals(b,'ou',0,N).get(seed)
            if w is None:continue
            mu=w.mean();sd=w.std(ddof=1);u=(x-mu)/sd;v=(w-mu)/sd
            ed=np.r_[-np.inf,np.linspace(-6,6,121),np.inf]
            r=dict(B0=b,kernel=k,tau=t,N=N,seed=seed,JS=float(jensenshannon(np.histogram(u,ed)[0],np.histogram(v,ed)[0])),Q=np.quantile(abs(u),.99)/np.quantile(abs(v),.99),W1=wasserstein_distance(x,w))
            for q in [2,3,4]:
                hits=int(np.sum(abs(u)>q));ref=int(np.sum(abs(v)>q));r['hits'+str(q)]=hits;r['ref'+str(q)]=ref;r['R'+str(q)]=hits/ref if ref else np.nan
            result.append(r)
        return result
    def point(ax,x,rr,metric,label=None,color=None):
        y=np.array([r[metric] for r in rr]);y=y[np.isfinite(y)]
        if not len(y):return
        ax.errorbar(x,y.mean(),yerr=y.std(ddof=1)/np.sqrt(len(y)) if len(y)>1 else None,fmt='o',label=label,color=color)
    if pooled_tail_csv:
        plot_pooled_figure5(pooled_tail_csv,out,dpi)
    else:
        print('Figure 5 omitted: supply --pooled-tail-csv from the dedicated tail campaign.')
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.15))
    for bi,b in enumerate([.005,.01,.02]):
        for t in [0,.2,1]:
            rr=metrics(b,'ou',t,10.);rows+=rr
            if rr:point(ax[0],t,rr,'Q',label=r'$B_0=%g$'%b if t==0 else None,color='C'+str(bi))
        ts=np.linspace(0,1,101);ax[0].plot(ts,[pred(b,'ou',t,10.) for t in ts],':',color='C'+str(bi))
    for ti,t in enumerate([.2,1]):
        for b in [.005,.01,.02]:
            rr=metrics(b,'ou',t,10.)
            if rr:point(ax[1],b,rr,'W1',label=r'$\tau_c=%g$'%t if b==.01 else None,color='C'+str(ti))
    ax[0].set(xlabel=r'$\tau_c$',ylabel=r'$Q_{0.99}/Q_{0.99}^{(0)}$',title=r'(a) $N=10$');ax[1].set(xlabel=r'$B_0$',ylabel=r'$W_1$ ($\zeta$ proxy)',title=r'(b) $N=10$')
    for a in ax:a.legend(fontsize=8)
    save(fig,6)
    fig,ax=plt.subplots(2,3,figsize=(7.2,4.9))
    for i,N in enumerate([2.,10.]):
        for ki,k in enumerate(['ou','md']):
            for t in [.2,1]:
                rr=metrics(.01,k,t,N);rows+=rr
                if not rr:continue
                for j,m in enumerate(['JS','R3','Q']):point(ax[i,j],t,rr,m,label={'ou':'OU','md':'Mahbub–De'}[k] if t==1 else None,color='C'+str(ki))
            ts=np.linspace(.2,1,51);ss=[pred(.01,k,t,N) for t in ts]
            for j,ys in enumerate([[gaussian_js(s) for s in ss],[norm.sf(3/s)/norm.sf(3) for s in ss],ss]):ax[i,j].plot(ts,ys,':',color='C'+str(ki))
        for j,m in enumerate(['JS','R3','Q']):
            ax[i,j].set(xlabel=r'Matched $\tau_{\mathrm{int}}$',ylabel={'JS':r'$d_{\mathrm{JS}}$','R3':r'$R_3$','Q':r'$Q_{0.99}/Q_{0.99}^{(0)}$'}[m],title=r'(%s) $N=%g$'%(chr(97+i*3+j),N))
            ax[i,j].set_xticks([.2,.6,1.])
            if ax[i,j].get_legend_handles_labels()[0]:ax[i,j].legend(fontsize=8)
    save(fig,7)
    for t in TAUS:
        for N in TIMES:rows+=metrics(.01,'ou',t,N)
    rows=list({(r['B0'],r['kernel'],r['tau'],r['N'],r['seed']):r for r in rows}.values())
    if rows:
        with (out/'figure_metrics_per_seed.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    print('Figures 2--4 and 6--7 saved to',out,'; complete=',not missing)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',nargs='+',help='v5/v6 run roots containing manifest.json and job_*/result.pkl')
    p.add_argument('--out',required=True,help='New output directory')
    p.add_argument('--pooled-tail-csv',help='Separate pooled tail_ratios.csv for Figure5_pooled')
    p.add_argument('--dpi',type=int,default=300)
    a=p.parse_args()
    try:
        make(a.roots,a.out,a.pooled_tail_csv,a.dpi)
    except (ValueError,FileNotFoundError) as exc:
        p.exit(2,'Input error: '+str(exc)+'\n')
