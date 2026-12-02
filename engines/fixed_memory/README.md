# Stochastic inflation revision v6.0: memory and first passage

This package implements reviewer follow-up A (controlled damped linear benchmark)
and B (time-dependent plateau first passage). It includes the original v5 fixed-N
analysis and the supplied high-statistics Figures 2-7 as frozen references.
The new experiments use `run_memory.py`; old `run.py`/`model.py` remain unchanged.
There is no claim here of physically strong gauge backreaction, nor a conversion
of fixed-N proxy PDFs to a curvature power spectrum.

## Install and validate

Python 3.10-3.12 (3.11 recommended). Dependencies are pinned in requirements.txt.
Existing cluster conda environment:

```bash
conda activate stoch-v4
export PYTHON_BIN="$CONDA_PREFIX/bin/python"
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" tests/validate_memory.py
```

Alternatively load an available Python 3.11 module, then:

```bash
BOOTSTRAP_PYTHON=python3 bash setup_env.sh
source .venv/bin/activate
export PYTHON_BIN="$PWD/.venv/bin/python"
```

Do not point PYTHON_BIN at .venv unless it was actually created.
`setup_env.sh` supports WHEELHOUSE for installation without internet.

## Run order on Slurm

From the unpacked stoch_revision_v6 directory:

```bash
MAX_PARALLEL=8 bash submit_memory.sh smoke all runs/v6_smoke_01
```

After smoke finishes, inspect `runs/v6_smoke_01/analysis_memory/status.json`
and `report.html`. Smoke uses 128 trajectories and one seed: pipeline checks ONLY.
Then run the pilot campaigns (no need to rerun the original fixed-N campaigns):

```bash
MAX_PARALLEL=8 bash submit_memory.sh pilot A runs/v6_A_pilot_01
MAX_PARALLEL=8 bash submit_memory.sh pilot B runs/v6_B_pilot_01
```

These are independent arrays: launching both permits up to 16 concurrent tasks.
Use MAX_PARALLEL=4 for each if the desired combined maximum is eight.
Default partition fat, one CPU per task, 4 GB, 48 h; analysis 8 GB, 4 h.
Set PARTITION, ACCOUNT, MEMORY, WALLTIME as needed for the cluster.
Slurm itself was not accessible during package validation.

After evaluating censoring, runtime and convergence in the pilots:

```bash
MAX_PARALLEL=8 bash submit_memory.sh production A runs/v6_A_prod_01
MAX_PARALLEL=8 bash submit_memory.sh production B runs/v6_B_prod_01
```

| Profile | Suite A jobs | Suite B jobs | Paths per job | Seeds |
|---|---:|---:|---:|---:|
| smoke | 24 | 6 | 128 | 1 |
| pilot | 216 | 90 | 2,000 | 3 |
| production | 720 | 600 | 20,000 | 10 |

A includes both unabsorbed and first-passage jobs, all controls and both time
steps. B production includes two source amplitudes; pilot only B0=0.01.
Controls repeated at different target tau are intentional independent comparison
entries; never pool their duplicated seed samples across target tau groups.
Production is substantial: assess pilot cost before submitting the full arrays.
No automatic production submission or scientific acceptance decision is made.

Optional tau=65 stress test (adds to B; not a calibrated physical memory time):

```bash
MAX_PARALLEL=8 bash submit_memory.sh pilot B runs/v6_B_long_01 --long-memory
```

Additional time-step refinement:

```bash
MAX_PARALLEL=8 bash submit_memory.sh pilot A runs/v6_A_finer_01 --dt-scale 0.25
MAX_PARALLEL=8 bash submit_memory.sh pilot B runs/v6_B_finer_01 --dt-scale 0.25
```

Preparation only: prefix the same submission command with DRY_RUN=1.
Once prepared, submitting the same command uses the frozen source in OUT/code.
Do not edit a running campaign's frozen code. New settings require a new output
root. After jobs have stopped, RESUBMIT=1 resubmits all indices: completed cases
are skipped and interrupted cases resume from atomic checkpoints. If an earlier
array failed, its dependent analysis may remain pending; inspect/cancel that
obsolete analysis job before resubmitting. No automatic Slurm cancellation.

Local pipeline test: `bash run_memory_local.sh smoke all runs/local_smoke`.
Manual analysis: `"$PYTHON_BIN" OUT/code/analyze_memory.py OUT`.
Incomplete campaigns fail analysis by default; `--allow-incomplete` is exploratory.

## A: controlled benchmark

```
dX = -lambda X dN + eta dN + vac dW1
deta = -eta/tau dN + B0/tau dW2
```

lambda=1, X0=1, absorbing boundary X=0, B0=1, vac=0.2; horizon N=30.
The boundary and initial field do not change between controls.
Scan lambda*tau = 0.03,0.1,0.3,1,3. Stationary initial eta for all;
add zero-initial eta at tau=1. dt=0.001 and 0.0005 (smoke is coarser).
Linear (X,eta) endpoint transition and covariance are exact matrix exponentials;
white linear endpoints also exact. Fixed simulations verify finite-time variance
against the full analytic covariance with the actual initial condition.

Three controls:
- colored: the stated OU source;
- white_equal: same B0, same integrated source covariance;
- white_matched: Bwhite^2=B0^2/(1+lambda*tau), vacuum unchanged.

Matching in A means stationary unabsorbed variance. It is NOT a finite-time
variance match when the initial noise is zero. Transient differences must be
interpreted accordingly. The plotted analytic white FPT survival for boundary 0
is erf(X0*sqrt(lambda)/sqrt((vac^2+Bwhite^2)*(exp(2*lambda*N)-1))).

## B: plateau first passage

Uses the original V0=1e-10, beta=5, phi0=5.5, end epsilon_V=1 (~0.94018).
The gauge drift is weak; source B0 remains phenomenological and independent.
Scan tau=0.2,1,3,10 (optional 65); stationary eta, plus zero eta at tau>=10.
Production B0=0.01 and Bvac(phi0) ~9.086e-7. The latter is a vacuum-scale
source control, not observational calibration. Horizon N=120, dt=0.01/0.005.

The white-matched coefficient is computed before any stochastic runs, with
source-only linearized covariance along the deterministic trajectory:

```
p' = A(p)
v' = 2 A'(p) v + 2 c
c' = (A'(p)-1/tau) c + u
u' = -2 u/tau + 1/tau^2
w' = 2 A'(p) w + 1
alpha = v(Tdet)/w(Tdet), Bwhite = B0*sqrt(alpha)
```

Tdet ~62.4816416. Initial v,c,w=0; u=1/(2tau) for stationary noise,
u=0 for zero noise. Vacuum noise remains unchanged. This matches the field
variance in the time-dependent linear reference at ONE time, not the nonlinear
variance, not a whole covariance history and not the FPT distribution.
For tau=1 stationary, alpha ~0.976919475. Parameters and reference histories
are stored in manifest.json/background_reference.json.
The sign is A'>0 on this plateau: lambda=-A'<0. No stationary damped variance
formula is applied to this model. Figure12 reports |A'|tau along the background.

## Output and interpretation

Each case writes immutable config + fingerprint, result.pkl, history.csv,
complete.json and (FPT) first_passage.npz. The NPZ contains time,event,eta_hit.
For censored paths time=H, event=False, eta_hit=NaN. White eta_hit is undefined.
Result pickle stores joint snapshots (up to 1024 first-index survivors per time)
and their trajectory indices and total survivor counts. Load only trusted pickles.

Analysis creates PNG and vector PDF figures:
- Figure8: full survival, log survival (B zoomed), eta at absorption;
- Figure9: pooled passage quantiles 50%,90%,99%; unresolved values > horizon;
- Figure10: unabsorbed benchmark variance against finite-time analytic reference;
- Figure11: joint survivor snapshots in (phi,eta), first seed;
- Figure12: plateau local dynamical scale |A'|tau;
- Figure13: colored-minus-white survival differences with pointwise 95% intervals.

It also creates fpt_per_seed.csv, fpt_pooled.csv, paired_comparisons.csv,
timestep_comparison.csv, survival.csv, survival_differences.csv, benchmark_variance.csv and report.html.
95% intervals use Student-t across matched seeds, are pointwise and not corrected
for multiple comparisons. Quantile differences are not reported if ANY paired
seed has an unresolved quantile. Raw paired seed summaries remain available.
No significance claim should rest on a pilot or a lone quantile.

With a common administrative horizon and no other censoring, pooled empirical
survival equals Kaplan-Meier before that horizon. RMST is E[min(T,H)], NOT E[T]
when paths remain censored. No mean over completed paths is used. Quantiles whose
CDF threshold was not reached remain NaN. If many paths survive at H, increase
the horizon in a NEW campaign (do not reinterpret censored times as events).

Important numerical limits:
- Exact linear endpoints do not imply exact first-passage detection.
- Crossings use endpoint detection with linear interpolation. Excursions that
  cross and return within a step can be missed. eta_hit is also interpolated.
- The analytic white FPT reference and dt pair quantify this bias. The supplied
  validation observed survival errors +0.02076 at dt=.001 and +0.00684 at
  dt=.00025 in one 12,000-path test; remaining error includes sampling noise.
  Further refinement may be required before a publication-level FPT claim.
- B uses Euler drift/vacuum with exact joint OU endpoint/integrated kick.
  Compare controls at the same dt; the deterministic Euler time shift can exceed
  vacuum-scale stochastic shifts. Absolute passage means need extrapolation.
- Matching seeds pairs comparison blocks; paths are NOT Brownian-nested across dt.
- Survivor variances are conditional; never use them as unabsorbed calibration.
- This version does not implement a backward-PDE solver or strong-backreaction
  microphysics. New A/B runs use OU; existing MD Figures2-7 remain references.

Evidence sought: a colored-vs-white_matched FPT difference that is reproducible
across seeds, stable under timestep refinement, not dominated by censoring or
initialization, and consistent with the independent white/variance benchmarks.
A stationary variance match alone cannot establish identical FPT statistics.

## Reference Figures 2-7

The supplied high-statistics v5 figures, CSV and completeness status are bundled
in reference_figures_v5 and copied into every new analysis report. These are
clearly marked references, never relabelled as v6 results. The original fixed-N
figure code and old pipeline remain available. To regenerate from cluster data:

```bash
bash regenerate_reference.sh runs/reference_figures_v5 \
  ../stoch_revision_v5/runs/late_time_01 \
  ../stoch_revision_v5/runs/paper_highstat_01
```

Adjust paths to the actual old roots. Do not pass v6 A/B roots to this script.
Known historical limitation: Figure5 uses averages of per-seed tail ratios,
excluding undefined zero-denominator cases. Its sparse q=4 points are reference
only, not publication-ready. v6 FPT survival uses pooled counts including all
trajectories and does not use this estimator. Correcting that old fixed-N figure
requires a separate clearly-labelled reanalysis; reference copies stay intact.

## Validation supplied

`tests/validate_memory.py` checks the exact Gaussian semigroup, Monte Carlo
variance, bitwise restart including passage/eta at passage, analytical white FPT,
censoring/quantile logic, plateau matching and the white-noise matching limit.
`tests/validation_memory_results.json` contains the actual local run results.
A 30-case smoke campaign exercised A/B and all three controls at two timesteps.
Smoke output is not a scientific result. Dependencies are pinned for reproducible
cluster setup; checkpoints assume a consistent Python/NumPy stack.
