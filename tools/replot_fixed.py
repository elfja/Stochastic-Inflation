#!/usr/bin/env python3
"""Render fixed-N figures using the raw outputs of the two archived v5 campaigns."""
import argparse
import subprocess
import sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('roots',nargs='+',type=Path)
p.add_argument('--out',type=Path,default=REPO/'figures/article')
p.add_argument('--pooled-tail-csv',type=Path,
               default=REPO/'data/reference/fig5_tails_dt0005_01/tail_ratios.csv',
               help='Pooled Figure 5 table; default is the archived finest-step result')
a=p.parse_args()
command=[sys.executable,str(REPO/'tools/execute.py'),str(REPO/'tools/paper_figures_publication.py')]
command += [str(p.resolve()) for p in a.roots]
command += ['--out',str(a.out.resolve()),'--pooled-tail-csv',str(a.pooled_tail_csv.resolve())]
subprocess.run(command,cwd=REPO/'engines/fixed_memory',check=True)
