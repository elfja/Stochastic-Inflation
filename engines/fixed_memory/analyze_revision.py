#!/usr/bin/env python3
import argparse,json,shutil,hashlib,platform,subprocess,sys
from pathlib import Path
import numpy,scipy,matplotlib
from paper_figures import make
from diagnostics_v5 import analyze

def main():
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');p.add_argument('--out',required=True);p.add_argument('--paper-roots',nargs='+');p.add_argument('--null-replicates',type=int,default=200);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    paper=a.paper_roots or a.roots
    make(paper,out/'paper_figures')
    status=json.loads((out/'paper_figures/figure_status.json').read_text())
    if not status['complete']:raise RuntimeError('Incomplete Figure2--7 grid. Complete missing cases listed in figure_status.json before treating this as a finished revision.')
    analyze(list(dict.fromkeys(a.roots+paper)),out/'diagnostics',a.null_replicates)
    html=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Figures 2–7 comparison</title><style>body{font-family:system-ui;margin:24px}section{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%}h2{margin-top:40px}</style><h1>Figures 2–7</h1><p>Left: uploaded v4 reference (20 October 2026). Right: current analysis. Scientific definitions and limitations: README.md.</p>']
    for n in range(2,8):
        html.append(f'<h2>Figure {n}</h2><section><div><h3>v4 reference</h3><img src="reference_figures_v4/Figure{n}.png"></div><div><h3>Current analysis</h3><img src="paper_figures/Figure{n}.png"></div></section>')
    html.append('</html>');(out/'compare_figures.html').write_text('\n'.join(html))
    src=Path(__file__).parent
    shutil.copytree(src/'reference_figures_v4',out/'reference_figures_v4',dirs_exist_ok=True)
    files={str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.py')}
    manifests={str(Path(r).resolve()):hashlib.sha256((Path(r)/'manifest.json').read_bytes()).hexdigest() for r in dict.fromkeys(a.roots+paper)}
    (out/'provenance.json').write_text(json.dumps(dict(revision='5.0',simulation_engine='v4 unchanged',python=sys.version,executable=sys.executable,numpy=numpy.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,code_sha256=files,manifest_sha256=manifests,paper_roots=paper,diagnostic_roots=a.roots),indent=2))
    (out/'environment_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    print('Revision report complete:',out)
if __name__=='__main__':main()
