#!/usr/bin/env python3
"""Small real-engine examples: plateau PDFs, exact linear variance and first passage."""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from runtime import prepare_engine, environment
prepare_engine(REPO / 'engines/fixed_memory')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import erf
from model import END
from run import simulate as fixed_run
from run_memory import simulate as memory_run
from memory_model import linear_variance
from replot_paper_statistics import configure_style


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=REPO / 'runs/quickstart')
    p.add_argument('--samples', type=int, default=1024)
    p.add_argument('--seed', type=int, default=12345)
    a = p.parse_args()
    if a.samples < 2:
        p.error('--samples must be at least 2')
    if a.out.exists():
        p.error('Choose a new --out directory (existing examples are preserved).')
    a.out.mkdir(parents=True)
    started = time.perf_counter()
    configure_style()
    plateau = []
    for tau in [0., .2, 1.]:
        plateau.append(dict(group='quickstart', model='plateau', mode='fixed',
                            V0=1e-10, beta=5., phi0=5.5, dt=.01, samples=a.samples,
                            Nmax=2., times=[2.], history_interval=.1, end=float(END),
                            B0=.01, kernel='ou', tau=tau, seed=a.seed))
    memory = []
    for mode in ['fixed', 'fpt']:
        for control in ['colored', 'white_equal', 'white_matched']:
            memory.append(dict(suite='A', target_tau=1., model='linear', mode=mode,
                lam=1., vac=.2, source_B0=1., B0=np.sqrt(.5) if control=='white_matched' else 1.,
                phi0=1., end=0., V0=1e-10, beta=5., initial='stationary',
                joint_samples=128, control=control, tau=1. if control=='colored' else 0.,
                dt=.005, Nmax=6., times=[1.,3.,6.], history_interval=.1,
                samples=a.samples, seed=a.seed, match_alpha=.5))
    for name, configs, runner in [('plateau', plateau, fixed_run), ('memory', memory, memory_run)]:
        root = a.out / name
        root.mkdir()
        (root / 'manifest.json').write_text(json.dumps(configs, indent=2) + '\n')
        if name == 'memory':
            (root / 'background_reference.json').write_text('[]\n')
        for i,c in enumerate(configs):
            runner(c, root / ('job_%04d' % i))
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.5))
    summaries = []
    for i,c in enumerate(plateau):
        with (a.out/'plateau'/('job_%04d'%i)/'result.pkl').open('rb') as stream:
            result = pickle.load(stream)
        phi = result['snapshots']['2.0']['phi']
        axes[0,0].hist(phi, bins=40, density=True, histtype='step', label=rf'$\tau_c={c["tau"]:g}$')
    axes[0,0].set(xlabel=r'$\phi$', ylabel='Probability density', title='Plateau at $N=2$')
    labels = {'colored':'Colored', 'white_equal':'White: equal strength', 'white_matched':'White: variance matched'}
    for i,c in enumerate(memory):
        root = a.out/'memory'/('job_%04d'%i)
        if c['mode']=='fixed':
            h=np.genfromtxt(root/'history.csv',delimiter=',',names=True)
            axes[0,1].plot(h['N'], h['phi_variance_survivors'], label=labels[c['control']])
            axes[0,1].plot(h['N'], h['unabsorbed_exact_variance'], ':', color=axes[0,1].lines[-1].get_color())
            theory=linear_variance(c,6.)
            summaries.append(dict(control=c['control'],variance=float(h['phi_variance_survivors'][-1]),exact_variance=theory))
        else:
            with np.load(root/'first_passage.npz') as data:
                t=data['time'];event=data['event']
            grid=np.linspace(0,6,301)
            surv=1-np.searchsorted(np.sort(t[event]),grid,side='right')/len(t)
            axes[1,0].plot(grid,surv,label=labels[c['control']])
            if c['tau']==0:
                exact=np.ones_like(grid);positive=grid>0
                exact[positive]=erf(c['phi0']*np.sqrt(c['lam'])/np.sqrt((c['vac']**2+c['B0']**2)*np.expm1(2*c['lam']*grid[positive])))
                axes[1,0].plot(grid,exact,':',color=axes[1,0].lines[-1].get_color())
            axes[1,1].plot(grid,surv,label=labels[c['control']])
    axes[0,1].set(xlabel=r'$N$',ylabel=r'$\mathrm{Var}(X)$',title='Unabsorbed benchmark; dotted: exact')
    axes[1,0].set(xlabel=r'$N$',ylabel=r'$S(N)$',title='First passage; dotted: exact white reference')
    axes[1,1].set(xlabel=r'$N$',ylabel=r'$S(N)$',yscale='log',ylim=(1/a.samples,1),title='Survival on logarithmic scale')
    for ax in axes.flat:ax.legend(fontsize=7)
    fig.suptitle('Quick demonstration: reduced ensemble and coarse timestep',fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out/'quickstart.pdf',bbox_inches='tight')
    fig.savefig(a.out/'quickstart.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    metrics=dict(example_only=True,paper_statistics_reproduced=False,environment=environment(),
                 samples_per_case=a.samples,seed=a.seed,variance_comparison=summaries,
                 elapsed_seconds=time.perf_counter()-started)
    (a.out/'quickstart_summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))
    print('Figure:', (a.out/'quickstart.pdf').resolve())


if __name__=='__main__':main()
