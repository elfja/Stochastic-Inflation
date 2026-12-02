#!/usr/bin/env python3
import argparse,json
from pathlib import Path

def prepare(source,dest):
    source=Path(source).resolve();dest=Path(dest).resolve()
    configs=json.loads((source/'manifest.json').read_text())
    base=[c for c in configs if c['group']=='baseline' and c['tau']==0]
    if not base:raise ValueError('No baseline white cases in source manifest')
    def ident(c):return tuple(c[k] for k in ['model','mode','V0','beta','phi0','B0','kernel','tau','seed','dt','samples'])+ (tuple(c['times']),)
    done={ident(c) for i,c in enumerate(configs) if (source/('job_%04d'%i)/'complete.json').exists()}
    wanted=[]
    for template in base:
        for b,taus,kernel in [(.01,[0,.05,.1,.2,.5,1],'ou'),(.005,[0,.2,1],'ou'),(.02,[0,.2,1],'ou'),(.01,[.2,1],'md')]:
            for t in taus:
                c=dict(template,B0=b,tau=t,kernel=kernel,times=[2.,6.,10.],Nmax=10.)
                c['group']='baseline' if b==.01 else 'paper_B0_'+str(b)
                if ident(c) not in done:wanted.append(c)
    dest.mkdir(parents=True,exist_ok=True);path=dest/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=wanted:raise ValueError('Existing completion manifest differs; choose new output directory')
    path.write_text(json.dumps(wanted,indent=2));(dest/'source_root.txt').write_text(str(source));print(len(wanted))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('dest');a=p.parse_args();prepare(a.source,a.dest)
