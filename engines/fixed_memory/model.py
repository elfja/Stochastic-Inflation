"""Revision v4: Mpl=1; Ito vacuum noise; stationary independent source.
The v3 module is retained solely for its tested source generators.
"""
import numpy as np
from scipy.integrate import solve_ivp
import legacy_v3 as old

END = np.log1p(2/np.sqrt(3))*np.sqrt(3/2)
a = np.sqrt(2/3)

def coefficients(x, c):
    x = np.asarray(x)
    if c['model'] == 'linear':
        return -c['lam']*x, np.zeros_like(x)+c['vac'], np.zeros_like(x)-c['lam']
    e = np.exp(-a*x)
    H2 = c['V0']*(1-e)**2/3
    drift = -2*a*e/(1-e) + c['beta']**2*H2/3
    slope = 2*a*a*e/(1-e)**2 + c['beta']**2*2*c['V0']*a*e*(1-e)/9
    return drift, np.sqrt(H2)/(2*np.pi), slope

def free_variance(t, B, tau, kernel='ou'):
    t=np.asarray(t,dtype=float)
    if tau == 0: return B*B*t
    if kernel == 'md':
        x=t/tau
        return B*B*tau*(np.logaddexp(x,-x)-np.log(2))
    x=t/tau
    f=x+np.expm1(-x)
    f=np.where(x<1e-3,x*x/2-x**3/6+x**4/24-x**5/120,f)
    return B*B*tau*f

def noise_setup(c, rng):
    B,tau,h=c['B0'],c['tau'],c['dt']
    if tau == 0:
        return np.empty((0,c['samples'])), None
    if c['kernel']=='md':
        cascade=old.build_mahbub_de_discrete_cascade(2/tau,B,h)
        return old.sample_stationary_mahbub_de_state(cascade,c['samples'],rng),cascade
    return rng.normal(size=c['samples'])*B/np.sqrt(2*tau),None

def kick(state, cascade, c, rng):
    if c['tau']==0:
        return state,c['B0']*np.sqrt(c['dt'])*rng.normal(size=c['samples'])
    if cascade is None:
        return old._exact_ou_step_and_integral(state,c['dt'],c['tau'],c['B0'],rng)
    _,inc=old._mahbub_de_step_and_integral(state,slice(None),c['samples'],cascade,c['dt'],rng)
    return state,inc

def continuous_reference(c,times):
    """OU linear response along deterministic background; not a full nonlinear theory."""
    tau,B=c['tau'],c['B0']
    def rhs(t,y):
        p,v,cross,w=y
        A,b,ap=coefficients(p,c)
        if tau:
            return [A,2*ap*v+2*cross+b*b,(ap-1/tau)*cross+B*B/(2*tau),2*ap*w+b*b+B*B]
        return [A,2*ap*v+b*b+B*B,0,2*ap*w+b*b+B*B]
    sol=solve_ivp(rhs,[0,max(times)],[c['phi0'],0,0,0],t_eval=times,rtol=1e-9,atol=1e-18)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.y

def audit(c, grid=None):
    if grid is None: grid=np.linspace(END+0.02, max(6,c['phi0']),301)
    A,b,ap=coefficients(grid,c)
    gauge=c['beta']**2*c['V0']*(1-np.exp(-a*grid))**2/9 if c['model']=='plateau' else np.zeros_like(grid)
    slow=A-gauge
    return np.column_stack([grid,A,ap,b,np.full_like(grid,c['B0']),abs(ap)*c['tau'],
        np.divide(c['B0'],b,out=np.full_like(b,np.nan),where=b!=0),
        np.divide(abs(gauge),abs(slow),out=np.full_like(A,np.nan),where=slow!=0),
        np.divide(b*b+c['B0']**2,A*A,out=np.full_like(A,np.nan),where=A!=0)])
