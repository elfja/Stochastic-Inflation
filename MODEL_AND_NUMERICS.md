# Model, numerical methods and statistical observables

This document describes the executable code in this release. The defining
implementations are [model.py](engines/fixed_memory/model.py),
[memory_model.py](engines/fixed_memory/memory_model.py),
[run.py](engines/fixed_memory/run.py),
[run_memory.py](engines/fixed_memory/run_memory.py), and the
[tail engine](engines/tails/tail_run.py). The archived configuration files
specify the actual parameters used for each article campaign.

## 1. Conventions and plateau model

Time is the number of e-folds $N$, and the reduced Planck mass is set to
$M_{\rm pl}=1$. Let $a=\sqrt{2/3}$ and

$$
V(\phi)=V_0(1-e^{-a\phi})^2,\qquad
H^2(\phi)=\frac{V(\phi)}{3}.
$$

The drift and white vacuum amplitude implemented by the plateau branch are

$$
A(\phi)=-\frac{2a e^{-a\phi}}{1-e^{-a\phi}}
       +\frac{\beta^2 H^2(\phi)}{3},
\qquad
b_{\rm v}(\phi)=\frac{H(\phi)}{2\pi}.
$$

The first term is $-V'/V$. The second is the adopted phenomenological
gauge-backreaction closure. In this implementation $\beta$ enters the drift,
while $B_0$ independently sets the additive source strength. There is no extra
$\beta$-dependent multiplicative diffusion term in this branch.

The derivative used for linear-response calculations is

$$
A'(\phi)=\frac{2a^2e^{-a\phi}}{(1-e^{-a\phi})^2}
 +\frac{2\beta^2V_0a}{9}e^{-a\phi}(1-e^{-a\phi}).
$$

The potential slow-roll condition $\epsilon_V=(V'/V)^2/2=1$ defines the
absorbing endpoint

$$
\phi_{\rm end}=\sqrt{\frac32}\log\left(1+\frac{2}{\sqrt3}\right).
$$

The plateau campaigns use $V_0=10^{-10}$, $\beta=5$ and $\phi_0=5.5$.
Fields named "vac" and "lam" also occur in some manifests because the same
configuration machinery supports a linear model. Those fields are used only
by the linear branch; the plateau vacuum amplitude is always $H(\phi)/(2\pi)$.

## 2. White vacuum noise and an independent colored source

For $\tau_c>0$, the model is

$$
d\phi=A(\phi)\,dN+b_{\rm v}(\phi)\,dW_{\rm v}+\eta_g\,dN,
$$

$$
d\eta_g=-\frac{\eta_g}{\tau_c}\,dN+\frac{B_0}{\tau_c}\,dW_g,
\qquad
\mathbb E[dW_{\rm v}dW_g]=0.
$$

The stochastic integral with the state-dependent vacuum coefficient is Itô.
Only the additive source has finite memory. In its stationary state,

$$
C_{\rm OU}(s)=\mathbb E[\eta_g(N+s)\eta_g(N)]
 =\frac{B_0^2}{2\tau_c}e^{-|s|/\tau_c},
\qquad
\int_{-\infty}^{\infty}C_{\rm OU}(s)\,ds=B_0^2.
$$

Thus varying $\tau_c$ keeps the integrated source strength fixed. Its
instantaneous variance changes as $1/\tau_c$. The default initialization is
$\eta_g(0)\sim{\cal N}(0,B_0^2/(2\tau_c))$, independent of the deterministic
initial field. Dedicated memory-campaign controls instead use $\eta_g(0)=0$.
Stationary initialization of the source does not mean that the field is
initially stationary.

The exactly white branch uses

$$
d\phi=A(\phi)\,dN+b_{\rm v}(\phi)\,dW_{\rm v}+B_0\,dW_g.
$$

It is a separate branch, so the code never divides by a zero correlation time.

For reference, the white-noise density obeys

$$
\partial_N P=-\partial_\phi(AP)
 +\frac12\partial_\phi^2\left[(b_{\rm v}^2+B_0^2)P\right].
$$

The Markovian density in the augmented colored state obeys

$$
\partial_N P=
-\partial_\phi[(A+\eta_g)P]
+\frac12\partial_\phi^2[b_{\rm v}^2P]
+\frac1{\tau_c}\partial_{\eta_g}(\eta_gP)
+\frac{B_0^2}{2\tau_c^2}\partial_{\eta_g}^2P.
$$

These equations identify the generators and normalization. The main campaign
engines simulate trajectories; they do not solve the full two-dimensional
absorbing Fokker–Planck problem.

## 3. Exact OU endpoint and integrated source increment

Write $h=\Delta N$ and $r=e^{-h/\tau_c}$. The algorithm jointly samples

$$
\eta_{g,n+1}=r\eta_{g,n}+\epsilon_\eta,\qquad
I_n=\int_{N_n}^{N_n+h}\eta_g(s)\,ds
   =\tau_c(1-r)\eta_{g,n}+\epsilon_I.
$$

Conditional on the current source, the Gaussian innovation has

$$
\operatorname{Var}(\epsilon_\eta)=\frac{B_0^2}{2\tau_c}(1-r^2),
$$

$$
\operatorname{Cov}(\epsilon_\eta,\epsilon_I)=\frac{B_0^2}{2}(1-r)^2,
$$

$$
\operatorname{Var}(\epsilon_I)=B_0^2
\left[h-2\tau_c(1-r)+\frac{\tau_c}{2}(1-r^2)\right].
$$

The source endpoint and its integral must be correlated; replacing the
integral by an independent Gaussian would change the process. The
implementation uses expm1 and small-step series to limit cancellation.

For the nonlinear plateau the update is

$$
\phi_{n+1}=\phi_n+A(\phi_n)h
 +b_{\rm v}(\phi_n)\sqrt h\,Z_{{\rm v},n}+I_n,
\qquad Z_{{\rm v},n}\sim{\cal N}(0,1).
$$

For the white branch $I_n=B_0\sqrt h\,Z_{g,n}$ with independent Gaussian
innovations. Drift and multiplicative vacuum noise are evaluated at the left
endpoint. Exact integration of the OU source does not make the nonlinear
field update or boundary-crossing calculation exact. Timestep comparisons
remain necessary.

## 4. Damped linear benchmark and the white controls

Campaign A replaces the plateau by

$$
dX=-\lambda X\,dN+\sigma_{\rm w}\,dW_{\rm v}+\eta_g\,dN,
\qquad \lambda>0.
$$

For the colored model, $\mathbf y=(X,\eta_g)^T$ has matrices

$$
M=\begin{pmatrix}-\lambda&1\\0&-1/\tau_c\end{pmatrix},
\qquad
D=\begin{pmatrix}\sigma_{\rm w}^2&0\\0&(B_0/\tau_c)^2\end{pmatrix}.
$$

The v6 memory engine samples the exact unabsorbed grid-point transition

$$
\mathbf y_{n+1}=F\mathbf y_n+L\mathbf Z_n,\quad
F=e^{Mh},\quad
LL^T=Q=\int_0^h e^{Ms}D e^{M^Ts}\,ds.
$$

A block matrix exponential computes $F,Q$; a symmetric eigendecomposition
provides a covariance square root. Negative eigenvalues beyond numerical
tolerance are rejected. Tiny roundoff negatives are clipped.
The older fixed-time engine uses its Euler field update; the exact linear
transition described here belongs to run_memory.py.

For an unabsorbed stable process the stationary field variance is

$$
\operatorname{Var}(X)_\infty
=\frac{\sigma_{\rm w}^2+B_0^2/(1+\lambda\tau_c)}{2\lambda}.
$$

The finite-time variance is the first diagonal element of

$$
C(N)=C_\infty+e^{MN}(C_0-C_\infty)e^{M^TN},
$$

where the initial field variance is zero and the initial source variance
is either stationary or zero.

Three controls are compared:

| Manifest control | Source in the field equation |
|---|---|
| colored | OU source with the specified $\tau_c$ and $B_0$ |
| white_equal | White source of amplitude $B_0$ |
| white_matched | White source of amplitude $B_0/\sqrt{1+\lambda\tau_c}$ |

The last model matches the stationary unabsorbed variance. It does not match
the entire finite-time covariance or the first-passage law. Campaign A keeps
this same stationary matching rule for its additional zero-initial-source
control. The vacuum amplitude is unchanged for all three models.

## 5. Plateau variance matching

The plateau has a different local drift structure from the stable linear
benchmark. Campaign B computes its white matching factor along the
deterministic background $p'=A(p)$, up to its passage time $T_{\rm det}$.

For a unit-strength colored source, solve

$$
\begin{aligned}
v'&=2A'(p)v+2c,\\
c'&=(A'(p)-1/\tau_c)c+u,\\
u'&=-2u/\tau_c+1/\tau_c^2,\\
w'&=2A'(p)w+1.
\end{aligned}
$$

Initially $v=c=w=0$, with $u=1/(2\tau_c)$ for a stationary source and $u=0$
for a zero-initialized source. Here $v$ is the colored source contribution to
linearized field variance, $c$ the field–source covariance, and $w$ the
response to a unit-strength white source. Set

$$
\alpha=\frac{v(T_{\rm det})}{w(T_{\rm det})},
\qquad B_{\rm white}=B_0\sqrt{\alpha}.
$$

The independent vacuum contribution is held unchanged. This matches one
linearized source variance at a specified time; it does not fit FPT outcomes.
The reference ODEs use solve_ivp with relative tolerance $10^{-9}$,
absolute tolerance $10^{-11}$ and maximum step $0.1$.

The archived parameters give $T_{\rm det}\simeq62.48164$ and, for stationary
$\tau_c=1$, $\alpha\simeq0.9769195$. For B's zero-initial-source control at
$\tau_c=10$, the matching factor is recomputed for that initialization.
This differs from A's stationary matching prescription.

## 6. Mahbub–De kernel comparison

The fixed-time comparison also uses the normalized kernel

$$
C_{\rm MD}(s)=\frac{B_0^2}{2\tau_{\rm int}}
 \operatorname{sech}^2(s/\tau_{\rm int}).
$$

With the integral-time convention
$\tau_{\rm int}=\int_0^\infty C(s)\,ds/C(0)$, OU and MD kernels have the
same $C(0)=B_0^2/(2\tau_{\rm int})$ and integrated strength at matched time.

Let $n=2/\tau_{\rm int}$. The continuous spectrum is

$$
S_{\rm MD}(\omega)=B_0^2
 \frac{\pi\omega/n}{\sinh(\pi\omega/n)}
=B_0^2\prod_{j=1}^\infty
\left[1+\left(\frac{\omega}{jn}\right)^2\right]^{-1}.
$$

The implementation in legacy_v3.py uses eight explicit cascade poles and a
calibrated closure pole. It normalizes the discrete zero-frequency gain and
stationary output variance, and samples the stationary cascade state using a
discrete Lyapunov covariance. Its field increment is obtained by a trapezoidal
integration of cascade output. This is a finite-dimensional approximation
to the MD kernel, not an exact sampler of the infinite-pole process.

The free integrated-source variances used for analytical reference curves are

$$
V_{\rm OU}(T)=B_0^2[T-\tau_c(1-e^{-T/\tau_c})],
\qquad
V_{\rm MD}(T)=B_0^2\tau_{\rm int}\log\cosh(T/\tau_{\rm int}).
$$

Both tend to $B_0^2T$ at short correlation time. The expressions use stationary
initial source conditions.

## 7. First passage and censoring

For campaign A the endpoint is $X=0$, with $X_0=1$; for B it is
$\phi_{\rm end}$ with $\phi_0=5.5$. Define

$$
T=\inf\{N\geq0:\phi(N)\leq\phi_{\rm end}\},
\qquad S(N)=\Pr(T>N).
$$

When consecutive sampled endpoints straddle the boundary, the code records

$$
\widehat T=N_n+h\frac{\phi_n-\phi_{\rm end}}{\phi_n-\phi_{n+1}}.
$$

The source at the hit is linearly interpolated as well. Excursions that cross
and return above the boundary within one timestep are not detected by this
rule. This is why even the exact linear endpoint transition requires a
first-passage timestep study.

Unfinished trajectories at the administrative horizon $N_H$ carry
"event=false" and a recorded time $N_H$. They are censored observations, not
observed passages at the horizon. For this common-horizon design:

$$
\widehat S(t)=1-\frac{\#\{i:\mathrm{event}_i,\ T_i\leq t\}}{n},
\qquad 0\leq t\leq N_H,
$$

$$
\widehat{\mathrm{RMST}}=\frac1n\sum_i\min(T_i,N_H).
$$

The full passage mean and standard deviation are not reported as resolved
when censoring remains. An empirical quantile at probability $q$ is available
only when at least $\lceil qn\rceil$ events have been observed. Survivor-only
field moments in history.csv are conditional moments after absorption; they
must not be compared to an unabsorbed variance formula.

For the white linear benchmark with amplitude
$\sigma^2=\sigma_{\rm w}^2+B_{\rm white}^2$, the continuous-time reference is

$$
S_{\rm white}(N)=\operatorname{erf}
\left(\frac{X_0\sqrt{\lambda}}
{\sigma\sqrt{e^{2\lambda N}-1}}\right),\qquad S_{\rm white}(0)=1.
$$

The benchmark validation checks approach to this reference under refinement.

## 8. Fixed-time proxy and distribution diagnostics

At a prescribed observation time, let $p(N)$ be the deterministic background.
For negative drift on the relevant interval define

$$
g(\phi;p)=\int_p^\phi\frac{-1}{A(u)}\,du.
$$

The code evaluates this nonlinear remaining-e-fold proxy with 16-point
Gauss–Legendre quadrature. The historical fixed-time plotting pipeline
centers it separately for each seed:
$\zeta_{\rm proxy}=g-\langle g\rangle_{\rm seed}$.
It is a fixed-$N$ proxy. It is distinct from a sampled first-passage
fluctuation $T-\langle T\rangle$, and by itself does not compute a spatial
curvature power spectrum or a primordial-black-hole abundance.

Figures 2–4 combine the per-seed observations for plotting. Display PDFs use
120 bins over the white-reference mean $\pm5$ standard deviations and a
Gaussian smoothing of one bin; signed differences use the same edges.
The scalar metrics in Figures 6–7 are first evaluated for each seed and then
averaged, with standard errors across seeds.

Write $\nu_0=(\zeta_{\rm proxy}-\mu_0)/s_0$, where the mean and standard
deviation are from the white reference for that seed. The implemented
diagnostics include

$$
d_{\rm JS}(P,Q)=
\sqrt{\tfrac12D_{\rm KL}(P\|M)+\tfrac12D_{\rm KL}(Q\|M)},
\qquad M=\tfrac12(P+Q),
$$

$$
R_q=\frac{\Pr(|\nu_0|>q)}{\Pr_0(|\nu_0|>q)},\qquad
Q_{\rm ratio}=\frac{Q_{0.99}(|\nu_0|)}{Q_{0.99}^{(0)}(|\nu_0|)},
$$

and the one-dimensional Wasserstein distance $W_1$ in the unstandardized
proxy coordinate. The stored "JS" field is a distance, not the divergence.
The figure-metric JS histograms have 120 finite bins from $-6$ to $6$ plus
two overflow bins, and use natural logarithms. These are distinct from
legacy plotting functions that use a quantile-truncated range.

Finite-sample histogram bias remains possible. Calibration of a JS null
should use the actual per-seed sample size, centering, binning and averaging,
rather than treating a pooled ensemble as an interchangeable estimator.

The dotted curves in Figures 2–4 and 6–7 are free Gaussian references:

$$
s^2(N)=\frac{V_{\rm source}(N)+b_{\rm v}(\phi_0)^2N}
{[B_0^2+b_{\rm v}(\phi_0)^2]N}.
$$

Their width is scaled by $s$ relative to the measured white reference.
They describe free integrated-source broadening with frozen vacuum amplitude
and a linearized proxy. They are not solutions of the full nonlinear
absorbing problem.

## 9. Pooled Figure 5 estimator

The tail campaign retains sorted uncentered proxy observations at $N=2,6,10$.
An independent white calibration ensemble supplies $\mu_{\rm cal}(N)$ and
$s_{\rm cal}(N)$. Each colored production ensemble is centered by its own
pooled mean $\mu_\tau(N)$, computed over all its batches.

For $q\in\{2,3,4\}$ count strict exceedances

$$
k_\tau=\sum_i{\bf1}\{|g_{\tau,i}-\mu_\tau|>q s_{\rm cal}\},
\qquad
k_0=\sum_i{\bf1}\{|g_{0,i}-\mu_{\rm cal}|>q s_{\rm cal}\},
$$

$$
\widehat R_q=
\frac{k_\tau/n_\tau}{k_0/n_0}.
$$

The production white sample is independent of the calibration sample.
Calibration trajectories are not added to the white production denominator.
Pooled counts must be divided by their own sample sizes; averaging
per-batch ratios would give a different estimator, especially for sparse tails.
Historical per-seed Figure 5 counts cannot simply be appended to this estimator.

Uncertainty uses a joint batch bootstrap that recomputes calibration,
colored centering, thresholds and counts. Shared white/calibration replicate
indices preserve dependence across the reported ratios. The interval is an
envelope of bootstrap quantiles and conservative conditional binomial-ratio
bounds. Zero colored hits therefore give a positive upper bound; zero white
hits leave the ratio unresolved. These are approximate pointwise intervals,
not exact unconditional intervals or simultaneous confidence bands.

The ordinary intervals use $\alpha=0.05$. Separate planning intervals divide
$\alpha$ by the three declared looks. The archived tables preserve both.
This adjustment does not account for arbitrarily many additional,
data-dependent extensions.

The dotted Figure 5 reference is the source-dominated free-OU expression

$$
s^2=1-\frac{\tau_c}{N}(1-e^{-N/\tau_c}),
\qquad
R_q^{\rm G}=\frac{\overline\Phi(q/s)}{\overline\Phi(q)}.
$$

It omits the much smaller vacuum contribution and the nonlinear drift
response. No fitted tail model replaces the empirical counts.

## 10. Random numbers, restarts and interpretation

The engines use NumPy generators with explicit seeds and separated streams
for source initialization, source increments and vacuum increments. The
tail engine derives streams from the master seed, phase, case and batch.
Checkpoint files retain the RNG states as well as dynamical states and hit
records, and code/configuration fingerprints reject incompatible resumes.
Only trusted local pickle files should be read.

Different output times follow the same trajectories. A's fixed and FPT
calculations reuse seed streams, and some white controls are repeated
references. Tail campaign seed keys are also reused between timesteps.
These outputs must not be summed as independent ensembles.

Reproducibility means retaining code, parameters, estimator definitions,
seeds, initialization, timestep, horizon and software environment together.
Bitwise restart equality is tested within a fixed environment; identical
floating-point output across different platforms or dependency versions is
not promised. See [the reproduction guide](docs/REPRODUCING.md) for all grids
and [validation](docs/VALIDATION.md) for the actual release checks.
