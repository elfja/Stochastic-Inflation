# Stochastic inflation revision v5.0 — comparable Figures 2–7

This is a **code and diagnostics revision**, not a new set of production results.
The v4 simulation engine (`run.py`, `model.py`, `legacy_v3.py`) is byte-for-byte
unchanged. New diagnostics can read completed, trusted v4 result files.
Do not move a live v4 campaign into v5 or overwrite its code. Use a new folder.

## Quick start on the cluster

Unzip next to your existing `stoch_revision_v4` folder:

```bash
unzip Stochastic_inflation_revision_v5_cluster.zip
cd stoch_revision_v5
```

Option A: use your existing working conda environment:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate stoch-v4
export PYTHON_BIN="$CONDA_PREFIX/bin/python"
"$PYTHON_BIN" tests/validate.py
"$PYTHON_BIN" tests/validate_v5.py
```

Option B: create a project-local venv. Load the cluster's Python 3.11 module first
if needed; the exact module name is site-specific. `python` pointing to Python 2
will not work. With an existing Python 3.11 conda environment, you can use
`BOOTSTRAP_PYTHON="$CONDA_PREFIX/bin/python" bash setup_env.sh`.

```bash
bash setup_env.sh
source .venv/bin/activate
export PYTHON_BIN="$PWD/.venv/bin/python"
```

The setup pins NumPy 1.26.4, SciPy 1.12.0 and Matplotlib 3.8.4, installs their
dependencies and runs validation. It requires Python 3.10–3.12 and package access.
For offline installation provide `WHEELHOUSE=/path/to/wheels bash setup_env.sh`;
the wheelhouse must contain all dependencies compatible with the cluster Python
and platform. The venv itself is created on the cluster, not shipped in the ZIP.

## First: reanalyse the existing pilot and paper completion data

The paths below assume v4 and v5 are siblings. Change the completion folder if
you used another name. Supply **result directories**, not just uploaded CSVs:
the null controls need the individual trajectories in `result.pkl`.

```bash
"$PYTHON_BIN" analyze_revision.py \
  ../stoch_revision_v4/runs/pilot_01 \
  ../stoch_revision_v4/runs/paper_completion_01 \
  --out runs/reanalysis_v5_01
```

This does not rerun simulations or modify v4 results. It produces new Figures
2–7, statistical controls and a comparison page. An incomplete paper grid raises
an error with the missing cases listed in `paper_figures/figure_status.json`.
For the original v4 core diagnostics, `analyze.py OLD_ROOT` still works and writes
into that root; this is optional and separate from the read-only reanalysis above.

## Smoke test before submitting the targeted FPT campaign

```bash
bash submit_revision.sh smoke runs/v5_smoke_01
# Or run locally:
# bash run_local.sh runs/v5_local_smoke_01
```

The smoke campaign has 16 jobs, 64 paths per job and the complete paper figure
grid. It verifies the pipeline; its figures are NOT scientific results. The two
short FPT smoke cases start near the boundary. The fixed-N smoke timestep is .02,
while its FPT timestep is .002. The dependent analysis job starts after all
simulation jobs succeed.

## Recommended next simulations: targeted first-passage convergence

```bash
bash submit_fpt.sh runs/fpt_v5_01 \
  ../stoch_revision_v4/runs/pilot_01 \
  ../stoch_revision_v4/runs/paper_completion_01
```

40 independent job-array tasks: 2 amplitudes (B0=.01 and B0=Bvac(phi0)), white/OU
(tau=1), 2 timesteps (.002/.001), 5 seeds; 20,000 trajectories per task, Nmax=100.
The new FPT results are analysed together with the existing paper ensembles.
Figures 2–7 are regenerated **from the supplied fixed-N ensembles**, not from the
new FPT trajectories; this distinction is recorded in provenance.json.

Defaults: partition fat, one CPU/task, 4 GB/task, max 8 simultaneous tasks,
2-day limit; analysis 8 GB/4 hours. Override e.g.:

```bash
MAX_PARALLEL=12 PARTITION=fat WALLTIME=2-00:00:00 \
  bash submit_fpt.sh runs/fpt_v5_02 \
  ../stoch_revision_v4/runs/pilot_01 \
  ../stoch_revision_v4/runs/paper_completion_01
```

This is not a walltime estimate. Check the smoke run and the first FPT jobs for
cluster performance. Repeating the same submission reuses its immutable manifest
and frozen source; completed tasks exit immediately, interrupted tasks resume.
Do not submit overlapping arrays into the same result directory.

## Optional full campaigns

```bash
bash submit_revision.sh pilot runs/v5_pilot_01
# Only after reviewing the targeted results:
# bash submit_revision.sh production runs/v5_production_01
```

Pilot: 120 jobs, 3 seeds × 2,000 paths, dt=.002 (half-step checks .001).
Production: 200 jobs, 5 seeds × 50,000 paths, dt=.0002 (half-step .0001).
Both include the full paper grid plus physical-amplitude, near-end, restoring-toy,
and FPT diagnostics. A fresh pilot is optional if the completed v4 data exist.
Extra `--samples`, `--dt`, `--seeds` options are accepted by submit_revision.sh
on initial creation. For custom FPT grids edit a fresh campaign explicitly;
submit_fpt.sh intentionally fixes the recommended campaign settings.

## Output contract

`RUN/revision_report/` (or the `--out` directory for reanalysis) contains:

- `paper_figures/Figure2.png` ... `Figure7.png`, also all six PDF files.
- `reference_figures_v4/Figure2.png` ... `Figure7.png`: exact copies of the six
  user-uploaded reference figures from 20 October 2026, never relabelled as v5 data.
- `compare_figures.html`: new and reference figures side by side.
- `paper_figures/figure_metrics_per_seed.csv` and `figure_status.json`.
- `diagnostics/matched_null_per_seed.csv`: same-size white bootstrap controls,
  JS and W1, empirical medians and central 95% ranges.
- `diagnostics/independent_white_pairs.csv`: actual white–white comparisons
  between distinct seeds, with both reference directions recorded.
- `diagnostics/tail_intervals.csv`: q=2,3,4 counts, binomial probability intervals
  and conservative ratio intervals, with low-count flags.
- `diagnostics/linear_response_comparison.csv`: continuous time-dependent OU
  theory, paired linear MC, and full nonlinear MC.
- `diagnostics/fpt_deterministic_reference.csv`: discrete and continuous
  deterministic end times, corrected MC mean, weak-noise variance reference.
- `diagnostics/fpt_ratio_residuals.csv`, `fpt_seed_intervals.csv`, and
  `fpt_corrected_timestep_comparison.csv`, and `fpt_ratio_seed_intervals.csv`.
- `provenance.json` and `environment_freeze.txt`.

Each Slurm campaign keeps a frozen `code/` folder, immutable manifest, submission
environment, per-job checkpoint/RNG state, and logs. Python is selected explicitly
from `.venv`, activated conda/venv, or PYTHON_BIN. No system `python` fallback.

## Definitions and scientific limits

Figures 2–7 retain the v4 addon's mapping and estimators: PDFs; signed PDF
differences; survival; q=2,3,4 tail ratios; amplitude/quantile/W1 comparison;
OU–MD kernel comparison. The plotted zeta is the per-seed mean-centered
nonlinear deterministic Nrem integral, **not full stochastic delta-N**. The
v4 core analyze.py uses a linear proxy in its own outputs: do not mix those
with the figure-proxy diagnostics. The six uploaded references are v4 pilot
figures, not a claim of bitwise reproduction of every manuscript estimator.

Dotted figure curves remain the frozen-coefficient Gaussian baseline to preserve
comparability. Figure2 scales the Gaussian by measured white variance; it is not
an independent absolute-variance prediction. The separate linear-response table
uses the time-dependent deterministic background and continuous OU covariance ODE.
For MD, paired MC and kernel covariance diagnostics remain available; this code
does not pretend the OU ODE is an exact MD reference.

The null bootstrap draws two independent samples of the *same size as the data*
from the empirical white distribution and re-centers each just as for the plotted
proxy. Its bands are descriptive finite-sample controls, **not p-values** for
same-seed white/colored differences: those runs can share random increments.
Do not subtract the null median from JS or W1. Distinct-seed white pairs provide
a separate, genuinely independent control; pairs sharing a seed are not mutually
independent. Bootstrap cannot recover tails never sampled in the source data.

Tail probability intervals are exact Clopper–Pearson for a fixed threshold;
ratio intervals combine 97.5% marginal intervals (Bonferroni). Here the threshold
is fitted from white data, so threshold-estimation uncertainty is not included.
Zero white hits give an undefined point ratio and unbounded upper ratio interval.
The legacy Figure5 zero-hit arrows condition on the observed white rate; use the
new table for the more conservative two-denominator treatment. Sparse q=4 data
must not be presented as a measured absence of a tail.

FPT mean/variance are reported only if all events occur by Nmax; otherwise they
remain NaN. Seed summary intervals use Student-t and never mix sample sizes or
timesteps. Subtracting the deterministic same-dt crossing isolates its numerical
mean bias but does NOT eliminate stochastic discretization error. No Brownian
bridge crossing correction has been introduced. Compare both timesteps;
coarse and fine paths are not Brownian coupled. A fixed-N weak-noise variance
mapped to the deterministic boundary is an approximation, not exact FPT theory.

No CMB calibration or physical derivation of B0 is added. B0=Bvac only means
vacuum-comparable local noise. The restoring linear model is a validation example,
not evidence for a restoring regime of the plateau model.
MD remains the v4 approximate cascade; its covariance fit error must be considered
when interpreting subpercent residuals.

## Validation

`tests/validation_v4_engine.json` and `tests/validation_v5.json` record the local
validation run. Existing OU/kernel/restart/censoring tests and new full-grid,
null-size, binomial endpoint, deterministic-FPT-convergence and physical-half-step
tests passed. A complete 16-case local smoke report is checked separately.
No Slurm jobs have been executed on your cluster by this package's authoring run.
