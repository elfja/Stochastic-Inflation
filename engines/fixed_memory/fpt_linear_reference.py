#!/usr/bin/env python3
"""Weak-noise first-passage approximation, OU only. Not exact FPT theory.
Var(T) approximately Var(delta_phi(T_cl))/A(phi_end)^2.
"""
import argparse,json,csv
from pathlib import Path
from scipy.integrate import solve_ivp
from model import coefficients

def evaluate(c):
    tau,B=c['tau'],c['B0']
    def rhs(t,y):
        A,b,ap=coefficients(y[0],c)
        if tau:return [A,2*ap*y[1]+2*y[2]+b*b,(ap-1/tau)*y[2]+B*B/(2*tau),2*ap*y[3]+B*B+b*b]
        return [A,2*ap*y[1]+B*B+b*b,0,2*ap*y[3]+B*B+b*b]
    def stop(t,y):return y[0]-c['end']
    stop.terminal=True;stop.direction=-1
    sol=solve_ivp(rhs,[0,c['Nmax']],[c['phi0'],0,0,0],events=stop,rtol=1e-10,atol=1e-20,max_step=.1)
    if not sol.success or not len(sol.t_events[0]):raise ValueError('Deterministic boundary not reached')
    y=sol.y[:,-1];Aend=float(coefficients(c['end'],c)[0]);V=y[1]/Aend**2;W=y[3]/Aend**2
    return dict(group=c['group'],B0=B,tau=tau,T_classical=sol.t[-1],variance_linear=V,variance_white_linear=W,ratio_linear=V/W)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();root=Path(a.root)
    seen=set();rows=[]
    for c in json.loads((root/'manifest.json').read_text()):
        k=(c['group'],c['tau'])
        if c['mode']=='fpt' and c['kernel']=='ou' and k not in seen:rows.append(evaluate(c));seen.add(k)
    if not rows:raise SystemExit('No FPT OU configurations')
    out=root/'analysis';out.mkdir(exist_ok=True)
    with (out/'fpt_linear_reference.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    print(out/'fpt_linear_reference.csv')
