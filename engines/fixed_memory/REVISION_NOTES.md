# v5 revision decisions

## Retained for comparison

The stochastic stepping, potential, vacuum normalization, OU initialization,
MD cascade, seeds and FPT crossing convention have not changed. Uploaded pilot
Figures 2–7 are included byte-for-byte as reference images. The new plotter retains
the existing six-figure mapping and removes duplicate rows in the exported metric
table. A comparison HTML page shows the reference and current analysis together.

## Added

- Matched-size empirical white bootstrap controls and independent white-seed
  comparisons for JS and Wasserstein distances.
- Tail counts, conditional probability and ratio intervals, low-count flags.
- Time-dependent continuous OU linear reference alongside paired linear MC.
- Deterministic same-step first-passage time and mean-bias subtraction.
- Weak-noise FPT variance and ratio residuals, with seed-level Student-t intervals.
- Half-step FPT controls at vacuum-comparable amplitude as well as B0=.01.
- Full Figure2–7 grid in both pilot/production and a small pipeline smoke test.
- Explicit Python environment selection, venv bootstrap, frozen per-campaign
  source, manifests, package versions and figure reference provenance.

## Interpretation for the article revision

For constant coefficients and stationary OU forcing,
Var[integral eta dN] = B0^2 [N - tau (1-exp(-N/tau))].
The finite-window reference must be distinguished from the stationary filtering
factor 1/(1+lambda*tau) of a genuinely restoring linear mode. The plateau model's
local drift derivative is positive in the tested region; the restoring toy model
validates the solver but does not establish a restoring mechanism there.

Claims of additional physics should be based on resolved deviations from the
time-dependent linear reference, with sampling and timestep errors assessed.
The existing fixed-N diagnostic is a deterministic Nrem proxy. Do not relabel it
as a complete stochastic delta-N result or as a primordial power spectrum.

The attached manuscript's statements about narrowing PDFs, finite-memory
filtering, and amplitude robustness need to be revisited using these controls.
At present, JS and W1 excess over a continuum Gaussian reference is not by itself
evidence for additional dynamics: the finite-sample estimator is biased. An
approximately linear W1-amplitude trend is also not sufficient, because its
sampling contribution scales with amplitude.

This package intentionally does not supply invented production results or a
finished revised article. After reanalysis and the targeted FPT campaign, update
the numerical tables, physical interpretation and referee response together.
The full derivation/calibration of the additive source remains an open physical
modelling question, not a numerical change in v5.

## v5.0.1 plotting hotfix

Draw observed JS/W1 points above null-band lines (zorder=3). Previously, points
inside the grey bands were obscured. Include the kernel in tick labels.
No simulation, estimator, CSV value, or Figure2–7 definition changes.
