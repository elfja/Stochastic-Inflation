"""OU augmented model. Linear transitions exact; plateau uses Euler drift.
Bwhite match is a stated reference-model match, never fitted to FPT outcomes.
"""
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from model import coefficients, END

def transition(c,dt=None):
    h=c['dt'] if dt is None else dt
    lam=c['lam'];tau=c['tau'];b=c['B0'];vac=c['vac']
    if tau==0:
        F=np.array([[np.exp(-lam*h)]])
        Q=np.array([[(vac*vac+b*b)*(-np.expm1(-2*lam*h))/(2*lam)]])
    else:
        M=np.array([[-lam,1.],[0.,-1/tau]])
        D=np.diag([vac*vac,(b/tau)**2])
        Z=np.block([[M,D],[np.zeros((2,2)),-M.T]])
        E=expm(Z*h);F=E[:2,:2];Q=E[:2,2:]@F.T
    Q=(Q+Q.T)/2
    w,v=np.linalg.eigh(Q)
    if min(w)<-1e-10*max(1.,max(w)): raise ValueError('Nonpositive transition covariance')
    return F,v@np.diag(np.sqrt(np.maximum(w,0)))

def linear_variance(c,t):
    if c['tau']==0:
        return (c['vac']**2+c['B0']**2)*(-np.expm1(-2*c['lam']*t))/(2*c['lam'])
    M=np.array([[-c['lam'],1.],[0.,-1/c['tau']]])
    C=np.array([[(c['vac']**2+c['B0']**2/(1+c['lam']*c['tau']))/(2*c['lam']),c['B0']**2/(2*(1+c['lam']*c['tau']))],
                [c['B0']**2/(2*(1+c['lam']*c['tau'])),c['B0']**2/(2*c['tau'])]])
    C0=np.diag([0.,c['B0']**2/(2*c['tau']) if c['initial']=='stationary' else 0.])
    F=expm(M*t)
    return float((C+F@(C0-C)@F.T)[0,0])

def background_reference(c):
    """Source-only linear covariance and white source response, alongside background.
    Integrated source strength one; alpha=Vcolored(Tend)/Vwhite(Tend).
    Vacuum noise cancels in this variance match and is kept unchanged.
    """
    tau=c['target_tau']
    def end(t,y):return y[0]-END
    end.terminal=True;end.direction=-1
    def rhs(t,y):
        p,v,cross,u,w=y
        A,_,ap=coefficients(p,c)
        return [A,2*ap*v+2*cross,(ap-1/tau)*cross+u,-2*u/tau+1/tau**2,2*ap*w+1]
    y0=[c['phi0'],0.,0.,1/(2*tau) if c['initial']=='stationary' else 0.,0.]
    sol=solve_ivp(rhs,[0,1000],y0,events=end,dense_output=True,rtol=1e-9,atol=1e-11,max_step=.1)
    if not sol.success or not len(sol.t_events[0]):raise ValueError('Background did not reach end')
    T=float(sol.t_events[0][0]);y=sol.sol(T);alpha=float(y[1]/y[4])
    return T,alpha,sol
