#!/usr/bin/env python3
"""Replot saved paper statistics; no Monte Carlo simulation."""
import argparse
from pathlib import Path
from replot_paper_statistics import main

REPO=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,default=REPO/'figures/reference')
a=p.parse_args()
main(['--pooled-tail-csv',str(REPO/'data/reference/fig5_tails_dt0005_01/tail_ratios.csv'),
      '--metrics-csv',str(REPO/'data/reference/fixed_N_metrics_per_seed.csv'),
      '--out',str(a.out)])
print('Saved Figures 5--7 to',a.out.resolve())
