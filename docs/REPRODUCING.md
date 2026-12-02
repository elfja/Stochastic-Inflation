# Reproducing the calculations

Run commands from the repository root with the numerical environment activated.
The source/configuration snapshot is tied to metadata collected on 2026-12-01.
All eight listed campaigns have archived completion records; the large
production calculations were not rerun when preparing this release.

## 1. Three useful starting points

| Goal | Command | What it establishes |
|---|---|---|
| Exercise the physical engines quickly | python examples/quickstart.py | Small plateau, linear-variance and FPT runs |
| Render existing article statistics | python tools/replot_reference.py | Figures 5–7 from saved reference CSVs |
| Exercise calibration and pooled tails | python examples/tail_smoke.py | Small complete tail workflow |

Use fresh output directories for new examples. The production commands below
retain the original ensemble sizes; they are much more expensive.

The short example is intentionally not an article-statistics setting. It uses
1024 trajectories, plateau $\Delta N=0.01$ to $N=2$, and benchmark
$\Delta N=0.005$ to $N=6$. Increase the sample count to reduce sampling noise;
change timestep and horizon in a copied example/configuration for a
convergence study. Preserve the paper manifests when making new studies.

## 2. Archived campaign registry

~~~bash
python tools/reproduce.py list
~~~

| Campaign | Jobs/tasks | Purpose | Timesteps |
|---|---:|---|---|
| late_time_01 | 60 | Fixed-time OU reference and step control | .002, .001 |
| paper_highstat_01 | 110 | Remaining fixed-time amplitude/kernel grid | .002 |
| v6_A_pilot_01 | 216 | Linear memory/FPT benchmark and unabsorbed variance | .001, .0005 |
| v6_A_finer_01 | 216 | Refined linear benchmark | .00025, .000125 |
| v6_B_pilot_01 | 90 | Plateau first passage and white controls | .01, .005 |
| fig5_tails_01 | 900 grouped tasks | Earlier pooled tail reference | .002 |
| fig5_tails_dt001_01 | 900 grouped tasks | Tail timestep control | .001 |
| fig5_tails_dt0005_01 | 900 grouped tasks | Main pooled Figure 5 | .0005 |

The two engines are bundled under engines. Separate folders named stoch_v6
and stoch_tail_campaign are not needed to run this package, but their saved
campaign outputs remain the data sources when reusing existing cluster runs.
The new folder layout preserves the scientific engine files.

Preparation copies a frozen engine and its archived configuration into a
new run directory. It does not copy old completion records or start jobs.

~~~bash
python tools/reproduce.py prepare v6_A_pilot_01
python tools/reproduce.py run v6_A_pilot_01 --index 0
~~~

The second command runs one original-sized job, rather than the short example.
Repeat with other indices, or explicitly run the entire campaign serially:

~~~bash
python tools/reproduce.py run v6_A_pilot_01 --all
python tools/reproduce.py analyze v6_A_pilot_01
~~~

For another storage location, give the same output path to every action:

~~~bash
python tools/reproduce.py prepare v6_A_finer_01 --out /path/to/scratch/v6_A_finer_01
python tools/reproduce.py run v6_A_finer_01 --out /path/to/scratch/v6_A_finer_01 --index 0
python tools/reproduce.py analyze v6_A_finer_01 --out /path/to/scratch/v6_A_finer_01
~~~

Preparation rejects an unrelated existing directory. Subsequent operations
check the copied code/configuration hashes. Rerunning the same task uses the
engine's resume/completion logic. Do not run two workers on the same job or
batch simultaneously.

## 3. Slurm arrays

Prepare the campaign once on the login node. Then submit from this repository
root, with the environment already activated:

~~~bash
python tools/reproduce.py prepare v6_A_finer_01
export PYTHON_BIN="$(command -v python)"
sbatch --array=0-215%8 --partition=fat \
  scripts/slurm_array.sh v6_A_finer_01 runs/v6_A_finer_01
~~~

The partition name is an example for the original cluster; adapt it to the
available partition. The script requests one CPU and 4 GB per task, limits
numerical-library threading, and uses an explicit Python executable.
Adjust time and memory requests after a pilot on the target machine.
Slurm execution itself was not tested on a cluster for this release.

After all array tasks finish:

~~~bash
python tools/reproduce.py analyze v6_A_finer_01
~~~

For the main tail campaign:

~~~bash
python tools/reproduce.py prepare fig5_tails_dt0005_01
sbatch --array=0-899%8 --partition=fat \
  scripts/slurm_array.sh fig5_tails_dt0005_01 runs/fig5_tails_dt0005_01
~~~

After that array finishes:

~~~bash
python tools/reproduce.py analyze fig5_tails_dt0005_01 --bootstrap 1000
~~~

Indices 0–99 are independent white-calibration batches. Remaining tasks contain
one or more production batches, according to the final archived targets.
The engine executes those batches sequentially within a task. Incomplete
tail inputs are rejected.

Preparation reconstructs the final cumulative stage directly. Running every
earlier stage again would duplicate work, not create new statistics.

## 4. Fixed-time references: Figures 2–4 and 6–7

The selected figure ensemble uses 20,000 trajectories per seed and ten seeds,
giving 200,000 trajectories per parameter case. Outputs at $N=2,6,10$ follow
the same paths. The selected timestep is $\Delta N=0.002$.

| Scan | Parameter values |
|---|---|
| OU at $B_0=.01$ | $\tau_c=0,.05,.1,.2,.5,1$ |
| Amplitude | $B_0=.005,.01,.02$ at $\tau_c=0,.2,1$ |
| MD at $B_0=.01$ | $\tau_{\rm int}=.2,1$ |

The fourteen distinct cases use seeds 12345, 23456, 34567, 45678, 56789,
67900, 79011, 90122, 101233 and 112344. The loader selects 30 jobs from
late_time_01 and 110 from paper_highstat_01. The other 30 late_time_01 jobs
have $\Delta N=.001$ and form a separate timestep control.

To reproduce from the archived configurations, prepare and complete both
campaigns, then:

~~~bash
python tools/replot_fixed.py \
  runs/late_time_01 runs/paper_highstat_01 \
  --out figures/article
~~~

For existing cluster outputs, pass their real paths instead:

~~~bash
python tools/replot_fixed.py \
  ../stoch_revision_v5/runs/late_time_01 \
  ../stoch_revision_v5/runs/paper_highstat_01 \
  --out figures/article
~~~

Keep the root order shown. The historical loader chooses the first baseline
configuration, filters matching physics/timestep/sample size, and keeps the
first occurrence of each parameter/seed key. Inspect figure_status.json for
missing selected cases.

The output includes Figure5_pooled from the bundled finest-step table by
default. To use newly analyzed tail statistics, override that input explicitly:

~~~bash
python tools/replot_fixed.py \
  runs/late_time_01 runs/paper_highstat_01 \
  --pooled-tail-csv runs/fig5_tails_dt0005_01/analysis/n800-100-100-100-800-800/tail_ratios.csv \
  --out figures/article_reproduced
~~~

The original error about runs/late_time_01/manifest.json means that the supplied
path does not exist in that working directory. Replacing it by a v6 A/B
directory would change the experiment. Also retain the actual suffixes:
the archived name is v6_A_finer_01.

## 5. Pooled tails: Figure 5

All tail production batches have 50,000 trajectories. Each timestep also has
100 separate white-calibration batches, giving 5 million calibration paths.

| $\Delta N$ | White | $\tau_c=.05$ | .1 | .2 | .5 | 1 |
|---:|---:|---:|---:|---:|---:|---:|
| .0005 | 40 M | 5 M | 5 M | 5 M | 40 M | 40 M |
| .001 | 40 M | 5 M | 5 M | 5 M | 40 M | 40 M |
| .002 | 40 M | 20 M | 20 M | 20 M | 20 M | 40 M |

M denotes million production trajectories per case. Calibration is additional
and is excluded from the production denominator. Every path supplies all
three observation times. Use the final stage targets in configs/paper;
do not sum sample counts across cumulative stages or timesteps.

The master seed is 2026102505. Phase/case/batch keys distinguish streams within
a campaign; the same keys are reused across timestep studies.

Changing labels or fonts requires only replotting:

~~~bash
python tools/replot_paper_statistics.py \
  --pooled-tail-csv data/reference/fig5_tails_dt0005_01/tail_ratios.csv \
  --out figures/pooled_tails
~~~

The analysis action also writes a publication-style figure under
analysis/STAGE/publication. Statistical reanalysis from scratch requires the
saved sorted observations, calibration batches and completion metadata.
These large raw files are not included in this repository.

The archived automatic extension planner uses the maximum batch count across
cases to find the next global level. Once a case reaches 800 batches,
"cap_reached" can be true even when some cases still have only 100 batches.
Consequently "extend=false" is not a certificate that every precision target
was met. At the finest step, four small-$\tau_c$, late-time $q=4$ points have
adjusted relative halfwidths of about 20.01–22.06%, slightly above the 20%
planning target. The early $N=2,\tau_c=1,q=4$ point has only four colored hits.
Retain the reported uncertainty and inspect extension_plan.json.

The historical planner is preserved for provenance. A future extension should
use an explicit new, documented target/stopping plan; it should not silently
alter the reference campaign.

## 6. Memory and first-passage revisions

Campaign A uses $\lambda=1$, $\sigma_{\rm w}=.2$, $B_0=1$, $X_0=1$ and
boundary zero. Its colored grid is $\tau_c=.03,.1,.3,1,3$ with stationary
initialization, plus $\eta_g(0)=0$ at $\tau_c=1$.
Every grid point has colored, equal-strength white and variance-matched white
controls. Each uses 2000 trajectories for each of three seeds, at every
timestep. The horizon is $N_H=30$.

Each A campaign has 108 FPT jobs and 108 separate unabsorbed-variance jobs.
They share seed streams, so the latter are not extra independent FPT paths.

Campaign B uses the plateau with $B_0=.01$, $\tau_c=.2,1,3,10$, stationary
sources and an additional zero-initialized $\tau_c=10$ case. It uses the same
three controls, three seeds and 2000 paths per seed, with horizon $N_H=120$.
It has 90 FPT jobs.

For freshly prepared runs:

~~~bash
python tools/reproduce.py analyze v6_A_pilot_01
python tools/reproduce.py analyze v6_A_finer_01
python tools/reproduce.py analyze v6_B_pilot_01
~~~

For existing complete cluster directories that have no new preparation marker:

~~~bash
python tools/analyze_memory_publication.py ../stoch_revision_v6/runs/v6_A_finer_01
python tools/analyze_memory_publication.py ../stoch_revision_v6/runs/v6_B_pilot_01
~~~

Outputs include survival curves, passage quantiles, variance comparisons,
joint survivor snapshots and pointwise survival differences, together with
CSV tables and provenance. The v6 engine keeps source state as part of the
first-passage calculation. A fixed-$N$ proxy plot is not a replacement for it.

## 7. Metadata collection for all simulations

The collector searches recursively for supported manifests and tail
campaigns. Passing the common parent includes both old and new project
directories:

~~~bash
bash tools/collect_campaign_metadata.sh \
  --search-root /path/to/project-parent \
  --include-code \
  --output campaign_metadata_all.zip
~~~

Use repeated search roots when projects are stored separately:

~~~bash
bash tools/collect_campaign_metadata.sh \
  --search-root ../stoch_revision_v5 \
  --search-root ../stoch_revision_v6 \
  --search-root ../stoch_tail_campaign \
  --include-code \
  --output campaign_metadata_all.zip
~~~

First use --list-only to inspect discovery if necessary. The collector reads
metadata and optional source code, never starts jobs and does not open large
trajectory arrays. --include-histories additionally captures history.csv;
the default per-file size limit is 10 MiB. Read its collection warnings and
skipped-file list. The export can contain local paths; this release's public
inventory uses campaign names instead.

## 8. Preparing a public repository

Keep engines, tools, examples, configurations, reference tables, documentation,
CITATION.cff and LICENSE together. The .gitignore excludes generated runs,
plots, virtual environments and Slurm logs. The .gitattributes preserves
archived bytes used in scientific fingerprints.

After unpacking and reviewing:

~~~bash
python tools/verify_release.py
git init
git add .
git commit -m "Reproducible stochastic inflation release"
git tag v1.0.0
~~~

Add the chosen GitHub remote and upload from your account. Record its URL in
CITATION.cff and archive a release before citing a persistent DOI.
The distributed SHA256SUMS.txt describes this exact package; it will
intentionally report differences after edits. Retain the original manifest
with the release, and generate a new checksum manifest for a new release.
