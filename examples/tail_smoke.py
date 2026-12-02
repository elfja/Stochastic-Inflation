#!/usr/bin/env python3
"""Exercise the complete pooled-tail workflow with very small smoke ensembles."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,default=REPO/'runs/tail_smoke')
a=p.parse_args();out=a.out.resolve()
if out.exists():p.error('Choose a new --out directory')
def run(script,*args):
    subprocess.run([sys.executable,str(REPO/'tools/execute.py'),str(script)]+list(map(str,args)),check=True)
run(REPO/'engines/tails/tail_prepare.py','smoke',out)
stage='n4-4-4-4-4-4'
tasks=json.loads((out/'stages'/stage/'tasks.json').read_text())
for i in range(len(tasks)):run(out/'code/tail_run.py',out,stage,i)
run(out/'code/tail_analyze.py',out,stage,'--bootstrap',100)
print('Smoke only: small/zero counts do not resolve rare-tail probabilities.')
print('Report:',out/'analysis'/stage/'report.html')
