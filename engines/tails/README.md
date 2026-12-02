# Figure 5 high-statistics tail campaign v1.0

Separate from the v6 first-passage campaign. Runs the plateau model at fixed
N=2,6,10, B0=.01, V0=1e-10, beta=5, phi0=5.5, dt=.002. Full OU tau series:
0 (white), .05, .1, .2, .5, 1. Source initialized in its stationary distribution.
All three observations come from the same trajectory. No MD source in Figure 5.

## Start on the cluster

Unpack this archive next to your existing project; it is self-contained.

```bash
cd stoch_tail_campaign
conda activate stoch-v4
export PYTHON_BIN="$CONDA_PREFIX/bin/python"
"$PYTHON_BIN" validate_tails.py
MAX_PARALLEL=8 bash submit_tails.sh smoke runs/tail_smoke_01
```

Smoke: 4 batches x 256 trajectories per case and white calibration, dt=.02.
It validates execution only and never extends automatically. Expect unresolved
4-sigma values. Local alternative: `bash run_tails_local.sh runs/local_smoke`.

Then the requested campaign:

```bash
MAX_PARALLEL=8 bash submit_tails.sh production runs/fig5_tails_01
```

This command submits 200 array tasks: 100 independent white calibration batches,
and 100 production tasks. Each production task sequentially runs all six cases
for its batch index. Each batch has 50,000 trajectories. Thus the first stage has
5 million trajectories PER case, plus a separate 5-million white calibration:
35 million trajectories in total. Eight workers means eight CPUs, not 48 CPUs.

By default AUTO_EXTEND=1. On successful completion, analysis decides which colored
cases need another stage. It submits ONLY the additional batch indices needed,
first to 20 million and then at most 40 million per selected case. The independent
white production reference is extended to the largest colored sample size and
is shared by every comparison. The separate calibration remains at 5 million.
Maximum default total is 245 million trajectories (6 x 40m + 5m calibration).
No stage exceeds 1,000 array elements. At most one campaign simulation array is
active at a time in the normal automatic sequence.

To review each stage before more allocation, use:

```bash
AUTO_EXTEND=0 MAX_PARALLEL=8 bash submit_tails.sh production runs/fig5_tails_01
```

In this mode manually launch the saved plan when desired:

```bash
MAX_PARALLEL=8 bash submit_tails.sh production runs/fig5_tails_01 \
  --plan runs/fig5_tails_01/analysis/n100-100-100-100-100-100/extension_plan.json
```

Subsequent stage directory names list the six batch targets in tau order.
Check `extension_plan.json` in the latest completed analysis stage; if `extend`
is false, the automatic sequence stops. To stop all chaining, export AUTO_EXTEND=0
when submitting; cancelling already submitted jobs is managed with Slurm.
Some clusters forbid sbatch on compute nodes: in that case the report and plan
remain usable, and submit the plan manually from the login node.

Defaults: partition fat, 1 CPU and 4 GB per simulation task, walltime 48 h.
Analysis: 8 GB, 12 h. Override PARTITION, ACCOUNT, MEMORY, WALLTIME, MAX_PARALLEL.
Exported PYTHON_BIN points to the real activated environment. Shell scripts avoid
empty-array expansion under nounset, including on older Bash.
DRY_RUN=1 prepares immutable manifests/code without submitting.
RESUBMIT=1 is only for retry after old jobs have stopped: complete batches are
skipped, interrupted batches resume from atomic trusted checkpoints. Inspect any
obsolete dependent analysis jobs after a failed array; no jobs are auto-cancelled.

No conda environment? Load Python 3.10-3.12 (3.11 recommended), then:

```bash
BOOTSTRAP_PYTHON=python3 bash setup_env.sh
export PYTHON_BIN="$PWD/.venv/bin/python"
```

Requirements pinned. WHEELHOUSE supports offline installation.

## Observable and threshold

Store the raw nonlinear deterministic remaining-N proxy
  g(phi; background) = integral_background^phi [-1/A(u)] du,
using 16-point Gauss-Legendre quadrature, at N=2,6,10.
For each colored model, center using its pooled ensemble mean. The white center
and sigma come from the independent calibration ensemble. All tau values use
that SAME white sigma at each N. Count strictly |g-mu_case| > q*sigma_white for
q=2,3,4. The white production denominator uses the calibration mean and sigma.

This refines the old v5 per-seed centering to an ensemble-centering definition.
It is the same underlying proxy but a revised finite-sample estimator. Do NOT
append the old per-seed counts: their thresholds/centering differ. Historical
Figures2-7 are copied into each report unchanged and labelled as v5 references.
Their known sparse-tail ratio defect is not carried into the new Figure5_pooled.

Point estimator:
 Rq = (sum colored hits / sum colored trajectories) /
      (sum white hits / sum white trajectories).
No batch is dropped for having zero hits, and no mean of batch ratios is used.
Unequal colored/white sample sizes after selective extension are handled explicitly.

## Uncertainty and dependence

Joint nonparametric batch bootstrap (1,000 replicates by default, BOOTSTRAP env):
1. Resample independent white calibration batches; recompute mean and sigma.
2. Resample white production batches and recount events at each changed threshold.
3. Resample each colored model's batches, recompute its global center, and recount.
4. Reuse the SAME calibration and white replicate for ALL tau, N and q.

Within a batch, the N=2,6,10 observations stay together through resampling.
The same colored batch weights apply at all times and q. Cases use independent
simulation RNG streams. This preserves shared-reference and across-time dependence
in joint_bootstrap_ratios.npz (columns share replicate index); a covariance file
is also written when every replicate ratio is finite. No invalid zero-white
replicates are silently discarded: they produce an infinite upper uncertainty.

The reported interval is an envelope of the joint bootstrap percentile interval
and a Bonferroni-combined Clopper-Pearson count-ratio interval. The latter is a
conditional count safeguard, NOT an exact unconditional interval for estimated
thresholds and fitted centers. The combined intervals are approximate and
conservative, and are explicitly labelled accordingly. In particular, zero
colored counts retain a POSITIVE upper limit even when all bootstrap counts are
zero. Zero white counts yield an undefined point ratio / unbounded upper limit.

Tables/plots show nominal pointwise 95% intervals. The extension decision uses
alpha/3 for the three predeclared sample-size looks (5m,20m,40m), together with
at least 50 colored hits. This accounts conservatively for the planned looks
in the count component; bootstrap coverage remains approximate. These are NOT
simultaneous confidence bands across all taus/times/thresholds. Do not translate
"4 sigma threshold" into "4 sigma statistical detection".

## Automatic extension policy

Default precision goal: look-adjusted relative half-width <=20% for R4 at BOTH
N=6 and N=10 and >=50 colored hits at both times. A colored case that fails is
extended to the next global look. Cases meeting the goal retain their existing
batches; the common white sample may still grow for other comparisons.
Change the goal before creating the root with `--relative-precision 0.10`.
The precision goal must not be loosened post hoc to claim success.

N=2 is always measured and reported, but is NOT a default precision stopping
condition. At tau=1 its expected 4-sigma probability is about 1e-7, requiring
billions of ordinary Monte Carlo paths for a precise ratio. Up to 40m can still
leave only a few hits: report the broad interval / upper limit. The 40m cap is a
resource cap, not a promise that all points become resolved. extension_plan.json
lists unresolved cases even when the cap has been reached.

A single common campaign root/seed namespace is essential for pooling. Do not
merge cloned campaigns with the same master seed: they repeat the same paths.
Additional batches use SeedSequence([master_seed,phase,case,batch]), with separate
initialization/source/vacuum child streams. Different batch indices never restart
the same seed. The master seed is distinct from the previous v5/v6 campaigns.
Frozen engine hashes, campaign IDs and batch identities are checked on load.

## Storage, restart and runtime

Only sorted float64 proxy observations at three times are retained, plus moments,
counts and metadata. No time-resolved trajectory files. Sorted observations are
needed to recompute thresholds after changing calibration or bootstrap centers;
counts alone cannot do this correctly. They are in observations.npz, compressed.
Uncompressed observation budget: first stage ~840 MB, maximum all-case 40m stage
~5.88 GB, plus modest summaries/checkpoints. Keep them for reproducible reanalysis.

Checkpoint every 1,000 integration steps. It contains the current field, OU state,
RNG states, and observations already taken. Completed checkpoints are removed.
Statistical stage expansion does not rerun completed batches. Stochastic dynamics
uses the existing Euler drift/vacuum + exact OU integrated kick at dt=.002.
Increasing sample count does NOT remove timestep bias. To check dt=.001, create
a SEPARATE root with --dt .001; never pool two time steps. Runtime is not promised:
each production task runs up to six 50,000-path x 5,000-step simulations. Assess
actual pilot walltimes and set WALLTIME accordingly. Automatic extensions are
bounded but can represent substantial cluster work.

## Outputs

Under ROOT/analysis/STAGE:
- Figure5_pooled.png and .pdf: new pooled-count figure, approximate pointwise 95% CI;
  triangles indicate zero-hit upper limits.
- tail_ratios.csv: hits, sample sizes, centers, threshold scale, point ratio,
  nominal and look-adjusted intervals and precision indicators.
- counts_per_batch.csv: all counts under the final calibration/centering for
  this stage (recounted when data/calibration changes).
- white_calibration.csv: calibration size, mean, sigma and bootstrap spread.
- joint_bootstrap_ratios.npz and (if finite) joint_bootstrap_covariance.npz.
- extension_plan.json, status.json and report.html.
- reference_figures_v5/Figure2.png ... Figure7.png and original metrics/status.

Manual reanalysis uses the frozen code:
`"$PYTHON_BIN" ROOT/code/tail_analyze.py ROOT STAGE --bootstrap 1000`.
Missing batches stop inferential analysis; no partial stage silently passes.

## Verification

validate_tails.py checks the proxy integral against an independent analytic
integral, restart bitwise identity, disjoint RNG stream IDs, strict pooled tail
counts, positive zero-hit bounds, pooled moments and extension skipping/dedup.
validation_results.json contains the executed local checks. A complete small
simulation/analysis campaign was run locally. Slurm submission is tested using a
local mock; no real cluster jobs were submitted from this environment.
