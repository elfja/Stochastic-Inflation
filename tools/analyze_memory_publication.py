#!/usr/bin/env python3
"""Publication plots for completed v6 memory/FPT campaigns. No simulations.
Administrative censoring, pooled survival, paired seed uncertainty.
Do not concatenate different dt, amplitudes, initializations or target_tau.
"""
import argparse,csv,json,pickle,html,hashlib,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t as student
from scipy.special import erf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_inputs import load_manifest, check_memory_files
from replot_paper_statistics import configure_style

PNG_DPI=300
GENERATED_FILES=[]
CONTROL_LABELS={'colored':'Colored', 'white_equal':'White: equal strength',
                'white_matched':'White: variance matched'}

def control_label(name):
    return CONTROL_LABELS.get(name,name)

def family_title(family):
    suite,tau,B0,initial,dt=family
    source={'stationary':'stationary source','zero':'zero initial source'}.get(initial,initial)
    return (r'%s: $\tau_c=%g$, $B_0=%g$' % (suite,tau,B0)
            + '\n' + source + r', $\Delta N=%g$' % dt)


def save(fig,path,**kwargs):
    kwargs['dpi']=PNG_DPI
    fig.savefig(path,bbox_inches='tight',**kwargs)
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    GENERATED_FILES.extend([path,path.with_suffix('.pdf')])

def summary(times,events,horizon):
    times=np.asarray(times);events=np.asarray(events,bool);n=len(times)
    d=dict(n=n,events=int(events.sum()),censored=int((~events).sum()),rmst=float(np.mean(times)),survival_end=float(np.mean(~events)))
    # Common administrative horizon: empirical CDF/KM coincide before censoring.
    observed=np.sort(times[events])
    for q in [.5,.9,.99]:
        rank=int(np.ceil(q*n));d['q'+str(q)]=float(observed[rank-1]) if rank<=len(observed) else np.nan
    d['mean_T']=float(times.mean()) if events.all() else np.nan
    d['sd_T']=float(times.std(ddof=1)) if events.all() else np.nan
    return d

def ci(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return np.nan,np.nan
    return float(x.mean()),float(student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else np.nan

def writecsv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def analyze(root,allow_incomplete=False,out=None,dpi=300):
    global PNG_DPI,GENERATED_FILES
    PNG_DPI=int(dpi)
    GENERATED_FILES=[]
    if PNG_DPI<=0:raise ValueError('dpi must be positive')
    configure_style()
    root,manifest=load_manifest(root,'memory')
    missing=check_memory_files(root,manifest,allow_incomplete)
    out=Path(out).expanduser().resolve() if out is not None else root/'analysis_memory_publication'
    if out==root or out==root/'code' or out.name.startswith('job_'):
        raise ValueError('Choose a separate figure output directory, not the campaign root/code/job directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'status.json').write_text(json.dumps(dict(complete=not missing,missing_jobs=missing,expected=len(manifest)),indent=2))
    if missing and not allow_incomplete:raise ValueError(f'{len(missing)} jobs missing; analysis stopped. --allow-incomplete for exploratory plots only')
    rows=[];groups=defaultdict(dict);fixed=defaultdict(list);complete=[]
    for i,c in enumerate(manifest):
        if i in missing:continue
        d=root/('job_%04d'%i)
        if json.loads((d/'config.json').read_text())['config']!=c:raise ValueError('Manifest/config mismatch')
        family=(c['suite'],c['target_tau'],c.get('source_B0',1.),c['initial'],c['dt'])
        h=np.genfromtxt(d/'history.csv',delimiter=',',names=True)
        if c['mode']=='fixed':
            fixed[family].append((c,h));continue
        f=np.load(d/'first_passage.npz');times=f['time'];events=f['event']
        r=dict(job=i,suite=c['suite'],target_tau=c['target_tau'],source_B0=c.get('source_B0',1.),initial=c['initial'],dt=c['dt'],control=c['control'],seed=c['seed'],**summary(times,events,c['Nmax']))
        rows.append(r);groups[family].setdefault(c['control'],[]).append((c,times,events,f['eta_hit']))
    writecsv(out/'fpt_per_seed.csv',rows)
    pooled=[];comparisons=[];curves=[];fixedrows=[];survdiffs=[]
    for gi,(family,controls) in enumerate(sorted(groups.items())):
        title=family_title(family)
        fig,ax=plt.subplots(1,3,figsize=(9.0,3.0))
        for control,blocks in sorted(controls.items()):
            c=blocks[0][0];times=np.concatenate([b[1] for b in blocks]);events=np.concatenate([b[2] for b in blocks]);eta=np.concatenate([b[3] for b in blocks]);H=c['Nmax']
            r=dict(suite=family[0],target_tau=family[1],source_B0=family[2],initial=family[3],dt=family[4],control=control,seeds=len(blocks),**summary(times,events,H))
            pooled.append(r)
            grid=np.linspace(0,H,601);sort=np.sort(times[events]);surv=1-np.searchsorted(sort,grid,side='right')/len(times)
            ax[0].plot(grid,surv,label=control_label(control));ax[1].semilogy(grid,np.where(surv>0,surv,np.nan),label=control_label(control))
            if c['model']=='linear' and c['tau']==0 and c['end']==0:
                exact=np.ones_like(grid);positive=grid>0
                exact[positive]=erf(c['phi0']*np.sqrt(c['lam'])/np.sqrt((c['vac']**2+c['B0']**2)*np.expm1(2*c['lam']*grid[positive])))
                ax[0].plot(grid,exact,':',color=ax[0].lines[-1].get_color())
                ax[1].semilogy(grid,np.where(exact>=1/len(times),exact,np.nan),':',color=ax[1].lines[-1].get_color())
            if control=='colored' and events.any():ax[2].hist(eta[events],bins=40,density=True,alpha=.5,label=r'$\eta_g(T)$ (interpolated)')
            for tt,ss in zip(grid,surv):curves.append(dict(suite=family[0],target_tau=family[1],source_B0=family[2],initial=family[3],dt=family[4],control=control,N=tt,survival=ss))
        if family[0]=='B':
            alltimes=np.concatenate([b[1] for blocks in controls.values() for b in blocks])
            lo,hi=np.quantile(alltimes,[.001,.999]);pad=max((hi-lo)*.1,1e-8)
            ax[1].set_xlim(lo-pad,hi+pad)
        ax[0].set(xlabel=r'$N$',ylabel=r'$S(N)$',ylim=(0,1));ax[1].set(xlabel=r'$N$',ylabel=r'$S(N)$');ax[2].set(xlabel=r'$\eta_g(T)$',ylabel='Probability density')
        for a in ax:
            if a.get_legend_handles_labels()[0]:a.legend(fontsize=7)
        fig.suptitle(title);fig.tight_layout();save(fig,out/('Figure8_survival_%03d.png'%gi),dpi=180);plt.close(fig)
        # Plot passage quantiles; unresolved quantiles explicitly shown as lower bounds H.
        fig,ax=plt.subplots(figsize=(6.3,3.6))
        for j,(control,blocks) in enumerate(sorted(controls.items())):
            times=np.concatenate([b[1] for b in blocks]);events=np.concatenate([b[2] for b in blocks]);H=blocks[0][0]['Nmax'];r=summary(times,events,H)
            vals=[r['q'+str(q)] for q in [.5,.9,.99]];x=np.arange(3)+.15*(j-1)
            ax.plot(x,vals,'o-',label=control_label(control))
            for xx,v in zip(x,vals):
                if not np.isfinite(v):
                    ax.annotate(r'$T_q>H$',(xx,H),xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=8)
                    ax.update_datalim([[xx,H]]);ax.margins(y=.15)
        ax.set(xticks=range(3),xticklabels=['0.50','0.90','0.99'],xlabel=r'Quantile probability $q$',ylabel=r'Passage time $T_q$',title=title);ax.legend(fontsize=7);fig.tight_layout();save(fig,out/('Figure9_quantiles_%03d.png'%gi),dpi=180);plt.close(fig)
        source={b[0]['seed']:b for b in controls.get('colored',[])}
        for control in ['white_equal','white_matched']:
            other={b[0]['seed']:b for b in controls.get(control,[])};common=sorted(source.keys()&other.keys())
            if not common:continue
            H=source[common[0]][0]['Nmax']
            if family[0]=='B':
                tt=np.concatenate([source[seed][1] for seed in common]+[other[seed][1] for seed in common])
                low,high=np.quantile(tt,[.001,.999]);grid=np.linspace(low,high,101)
            else:grid=np.linspace(0,H,101)
            means=[];errors=[]
            for tt in grid:
                differences=[]
                for seed in common:
                    b=source[seed];w=other[seed]
                    differences.append(np.mean(~b[2] | (b[1]>tt))-np.mean(~w[2] | (w[1]>tt)))
                mean,half=ci(differences);means.append(mean);errors.append(half)
                survdiffs.append(dict(suite=family[0],target_tau=family[1],source_B0=family[2],initial=family[3],dt=family[4],comparison='colored minus '+control,N=tt,seeds=len(common),difference=mean,ci95_halfwidth=half))
            fig,ax=plt.subplots(figsize=(6.3,3.6));ax.plot(grid,means,label='Colored minus '+control_label(control))
            if len(common)>1:ax.fill_between(grid,np.array(means)-errors,np.array(means)+errors,alpha=.2,label='pointwise 95% CI across seeds')
            ax.axhline(0,color='k',ls=':');ax.set(xlabel=r'$N$',ylabel=r'$\Delta S(N)$',title=title);ax.legend(fontsize=7);fig.tight_layout();save(fig,out/('Figure13_difference_%03d_%s.png'%(gi,control)),dpi=180);plt.close(fig)
            for metric in ['rmst','survival_end','q0.5','q0.9','q0.99']:
                diffs=[]
                for seed in common:
                    b=source[seed];w=other[seed];s=summary(b[1],b[2],b[0]['Nmax']);t=summary(w[1],w[2],w[0]['Nmax']);diffs.append(s[metric]-t[metric])
                # Never silently drop unresolved seed quantiles.
                valid=bool(np.all(np.isfinite(diffs)));mean,half=ci(diffs) if valid else (np.nan,np.nan)
                comparisons.append(dict(suite=family[0],target_tau=family[1],source_B0=family[2],initial=family[3],dt=family[4],comparison='colored minus '+control,metric=metric,seeds=len(common),all_seeds_resolved=valid,difference=mean,ci95_halfwidth=half))
    for gi,(family,blocks) in enumerate(sorted(fixed.items())):
        fig,ax=plt.subplots(figsize=(6.3,3.6))
        for control in ['colored','white_equal','white_matched']:
            sel=[(c,h) for c,h in blocks if c['control']==control]
            if not sel:continue
            histories=np.array([h['phi_variance_survivors'] for c,h in sel]);h=sel[0][1]
            ax.plot(h['N'],histories.mean(axis=0),label=control_label(control));ax.plot(h['N'],h['unabsorbed_exact_variance'],':',color=ax.lines[-1].get_color())
            for c,hh in sel:fixedrows.append(dict(target_tau=c['target_tau'],initial=c['initial'],dt=c['dt'],control=control,seed=c['seed'],variance=float(hh['phi_variance_survivors'][-1]),exact=float(hh['unabsorbed_exact_variance'][-1])))
        ax.set(xlabel=r'$N$',ylabel=r'Unabsorbed $\mathrm{Var}(X)$',title=family_title(family));ax.legend();fig.tight_layout();save(fig,out/('Figure10_benchmark_%03d.png'%gi),dpi=180);plt.close(fig)
    # Saved joint snapshots are diagnostic subsets, not full ensembles.
    for i,c in enumerate(manifest):
        if i in missing or c['control']!='colored' or c['mode']!='fpt' or c['seed']!=manifest[0]['seed']:continue
        with (root/('job_%04d'%i)/'result.pkl').open('rb') as f:s=pickle.load(f)
        snaps=[(t,v) for t,v in s['snapshots'].items() if len(v['phi'])]
        if not snaps:continue
        ncols=min(3,len(snaps));nrows=(len(snaps)+ncols-1)//ncols
        fig,axes=plt.subplots(nrows,ncols,figsize=(7.2,2.7*nrows),squeeze=False)
        for ax,(t,v) in zip(axes.flat,snaps):ax.scatter(v['phi'],v['eta'],s=2,alpha=.3);ax.set(title=r'$N=%g$'%float(t),xlabel=(r'$X$ (survivors)' if c['model']=='linear' else r'$\phi$ (survivors)'),ylabel=r'$\eta_g$')
        for ax in list(axes.flat)[len(snaps):]:ax.set_visible(False)
        fig.tight_layout();save(fig,out/('Figure11_joint_job_%04d.png'%i),dpi=150);plt.close(fig)
    refs=json.loads((root/'background_reference.json').read_text())
    if refs:
        fig,ax=plt.subplots(figsize=(6.3,3.6))
        for r in refs:
            if r['initial']=='stationary':ax.semilogy(r['N'],r['chi'],label=r'$\tau_c=%g$'%r['tau'])
        ax.axhline(1,color='k',ls=':');ax.set(xlabel=r'$N$ along deterministic background',ylabel=r'$|A^{\prime}(\phi_{\mathrm{cl}})|\tau_c$');ax.legend();fig.tight_layout();save(fig,out/'Figure12_timescales.png',dpi=180);plt.close(fig)
    # dt convergence uses matched seeds, but RNG paths are not nested across dt.
    bydt=defaultdict(dict)
    for r in rows:
        key=(r['suite'],r['target_tau'],r['source_B0'],r['initial'],r['control'])
        bydt[key].setdefault(r['dt'],{})[r['seed']]=r
    dtrows=[]
    for key,levels in bydt.items():
        hs=sorted(levels)
        if len(hs)!=2:continue
        fine,coarse=hs;seeds=sorted(levels[fine].keys()&levels[coarse].keys())
        for metric in ['rmst','survival_end','q0.5','q0.9','q0.99']:
            differences=[levels[fine][seed][metric]-levels[coarse][seed][metric] for seed in seeds]
            valid=bool(np.all(np.isfinite(differences)));m,e=ci(differences) if valid else (np.nan,np.nan)
            dtrows.append(dict(suite=key[0],target_tau=key[1],source_B0=key[2],initial=key[3],control=key[4],dt_fine=fine,dt_coarse=coarse,metric=metric,seeds=len(seeds),all_seeds_resolved=valid,fine_minus_coarse=m,ci95_halfwidth=e))
    writecsv(out/'timestep_comparison.csv',dtrows)
    writecsv(out/'survival_differences.csv',survdiffs)
    writecsv(out/'fpt_pooled.csv',pooled);writecsv(out/'paired_comparisons.csv',comparisons);writecsv(out/'survival.csv',curves);writecsv(out/'benchmark_variance.csv',fixedrows)
    (out/'README.txt').write_text('95% intervals are pointwise Student-t intervals across paired seeds, not simultaneous tests.\nOne seed: uncertainty unavailable. RMST=E[min(T,H)], not mean T when censored.\nQuantiles beyond observed CDF are NaN. No omission of unresolved seed quantiles in comparisons.\nSurvivor variances are conditional and must not be used to calibrate unabsorbed variance.\nEta at hit is endpoint-interpolated; white eta is undefined. Linear endpoints exact, FPT discretization is not.\nFigures2-7: use regenerate_reference.sh with original v5 roots.\n')
    images=sorted(p for p in GENERATED_FILES if p.suffix=='.png')
    page=['<!doctype html><meta charset="utf-8"><title>Memory FPT publication figures</title>',
          '<style>body{font-family:serif;max-width:1100px;margin:2em auto}img{max-width:100%}</style>',
          '<h1>Memory and first-passage results</h1>',
          '<p>Input: '+html.escape(str(root))+'</p>',
          '<p>Complete: '+str(not missing)+'. Figures 8–13 retain their original numerical definitions. '
          'Logarithmic survival panels omit zero survival values. '
          'Pointwise intervals are unchanged.</p>',
          '<p>Fixed-N figures and the pooled tail campaign are separate outputs.</p>']
    for img in images:page.append('<h2>'+html.escape(img.stem)+'</h2><img src="'+img.name+'">')
    (out/'report.html').write_text('\n'.join(page))
    provenance=dict(input_root=str(root),output_root=str(out),
        manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        plotting_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        simulations_run=False,numerical_analysis='unchanged from v6 analyze_memory.py',
        complete=not missing,figure_png_count=len(images),
        figure_files=[p.name for p in GENERATED_FILES],
        campaigns_kept_separate=True)
    (out/'replot_provenance.json').write_text(json.dumps(provenance,indent=2))
    print(out)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',help='One completed v6 A or B campaign directory')
    p.add_argument('--out',help='Output directory (default: ROOT/analysis_memory_publication)')
    p.add_argument('--dpi',type=int,default=300)
    p.add_argument('--allow-incomplete',action='store_true')
    a=p.parse_args()
    try:
        analyze(a.root,a.allow_incomplete,a.out,a.dpi)
    except (ValueError,FileNotFoundError) as exc:
        p.exit(2,'Input error: '+str(exc)+'\n')
