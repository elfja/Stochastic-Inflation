# Release validation

These checks were performed on 2026-12-02. They validate this packaged code
and selected workflows; they are not a rerun of the full article production.

## Environments

| Component | Pinned numerical stack | Additional tested stack |
|---|---|---|
| Python | 3.12.16 | 3.12.16 |
| NumPy | 1.26.4 | 2.3.5 |
| SciPy | 1.12.0 | 1.17.0 |
| Matplotlib | 3.8.4 | 3.10.8 |

Both stacks passed the nine unit tests and the quick demonstration.
The default requirements use the pinned numerical stack. The complete pip
freeze of that local test environment is recorded in
validation/pinned_environment.txt as a receipt. It is not a universal lockfile
for every Python/platform combination.

The prepared GitHub Actions workflow uses Python 3.11 and 3.12 with the default
requirements. It has not yet been executed by GitHub.
Its action versions follow the official
[checkout](https://github.com/actions/checkout) and
[setup-python](https://github.com/actions/setup-python) usage documentation.

## Numerical checks

| Check | Observed result |
|---|---|
| Nine unit tests | All passed on both stacks |
| Frozen source/configuration identity | 692 original job fingerprints and three tail campaign identities match |
| Linear transition semigroup | Maximum error $1.11\times10^{-16}$ |
| Monte Carlo linear-variance validation | Relative error about 1.12% |
| White FPT survival comparison | Error decreased from 0.02076 to 0.00684 on refinement in the validation test |
| Fixed-time OU/MD restart | Bitwise equality in the test environment |
| Augmented FPT restart | Bitwise equality, including hit/source-at-hit state |
| Tail restart and stream identities | Passed |
| Censoring and unresolved quantiles | Passed |
| Pooled tail counts and white calibration | Passed |
| Zero-hit intervals | Positive upper bound verified |

The full numerical receipts are in validation/fixed_engine.json,
validation/memory_engine.json and validation/tail_engine.json.
These Monte Carlo checks use fixed seeds and stated tolerances; they do not
establish convergence for every scientific parameter.

The quick demonstration took about 0.99 seconds inside the script with the
pinned stack and 0.88 seconds with the additional stack. Timing excludes
imports and dependency installation and depends on hardware. Its 1024-path
sample shows visible fluctuations. For example, the colored final variance
was about 0.297 against the exact finite-time value 0.270. The demonstration
is not used as a high-precision variance estimate.

## End-to-end workflow checks

- Prepared all eight original campaign configurations in fresh directories.
- Ran job 0 of v6_A_pilot_01 at its original sample size and verified its
  completion fingerprint against the archived value.
- Ran the quick plateau/linear/FPT demonstration and inspected the figure.
- Ran the full small tail pipeline: four calibration batches and four
  production batches per case, analysis and publication replot.
- Rendered Figures 5–7 from the included article statistics, retaining input
  checksums and saved tail intervals.
- Generated fourteen small fixed-time cases to exercise the fixed-time
  plotting frontend and its separate pooled Figure 5 input.
- Ran the memory/FPT publication analyzer on the small demonstration outputs.

All workflow tests used temporary output directories outside the distribution.
Only the illustrative preview, its summary and validation receipts are
included in the release.

## Scope and limitations

The full multi-million-path tail campaigns and all 692 original-sized
fixed/memory jobs were not rerun. Raw production trajectory files were not
available in this package. The archived tables are supplied as reference
data, with source/configuration identity checks, rather than newly generated
production results.

Slurm submissions, Windows execution and a live GitHub CI run were not tested
here. Floating-point results can differ across library versions or hardware.
No claim of a platform-independent bitwise trajectory replay is made.

The source engines retain their scientific limitations: nonlinear Euler
stepping, grid-detected first passage, a finite MD cascade, finite-sample
histogram bias and approximate calibration-aware tail intervals. In particular,
the archived extension planner reaching its cap does not imply that every
small-tail precision target was achieved.

## Commands

~~~bash
python -m unittest discover -s tests -v
python tools/execute.py engines/fixed_memory/tests/validate.py
python tools/execute.py engines/fixed_memory/tests/validate_memory.py
python tools/execute.py engines/tails/validate_tails.py
python examples/quickstart.py --out runs/validation_quickstart
python examples/tail_smoke.py --out runs/validation_tails
python tools/replot_reference.py --out figures/validation_reference
python tools/verify_release.py
~~~

The final checksum command validates the distributed bytes. After intentional
source/documentation edits, differences from the original release are expected.
