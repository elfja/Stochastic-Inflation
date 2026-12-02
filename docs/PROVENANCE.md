# Provenance and scope

The package was assembled from the archived revision-v6 and tail-engine
packages and checked against the campaign metadata snapshot completed on
2026-12-01 at 13:17 UTC.

## Source identity

The original numerical engines are unmodified. The comparison in
provenance/engine_identity.json records individual source SHA256 values where
available and the combined engine identity used by the original job runner.
The copied v6 core also matches the fixed-time v5 engine files used by the
article reference campaigns.

All 692 stored job fingerprints for the five selected fixed-time/memory
campaigns were reconstructed from their configuration and numerical engine.
The three tail campaign IDs and combined engine hashes were checked against
their archived configurations.

For paper_highstat_01 the metadata did not contain individual frozen source
files/hashes. Its evidence is the match of the joint engine hash in all 110
job fingerprints. This differs from a direct per-file comparison and is
identified as such in the identity table.

New frontends, plotting interfaces, tests and documentation are outside the
frozen engines. In particular, tools/runtime.py adds a NumPy import
compatibility alias in memory when necessary. It does not rewrite
legacy_v3.py or change its archived checksum.

## Data lineage

| Data | Source and selection |
|---|---|
| fixed_N_metrics_per_seed.csv | Archived fixed-time figure statistics; ten seeds at $\Delta N=.002$ |
| fig5_tails_dt0005_01 | Final main Figure 5 analysis, stage n800-100-100-100-800-800 |
| fig5_tails_dt001_01 | Same final target stage at the comparison timestep |
| fig5_tails_01 | Earlier final stage n800-400-400-400-400-800 |
| v6_A_pilot_01 | Saved coarse benchmark/FPT analysis CSVs |
| v6_A_finer_01 | Saved refined benchmark/FPT analysis CSVs |
| v6_B_pilot_01 | Saved plateau FPT analysis CSVs |

The full inventory contains 15 discovered campaigns and 9826 job/batch
completion records. It includes earlier pilots and smoke runs to show the
broader history. A completion record is not by itself numerical validation,
and record counts are not counts of independent ensembles.

Eight campaigns define the selected article reproduction registry. Older
pilot, smoke and v5 FPT runs are retained in the inventory but are not
silently added to the selected article statistics.

The reference CSV bytes and original configuration bytes are preserved.
SHA256SUMS.txt covers the distributed files, including those tables. Large
raw observations, trajectories and checkpoints are excluded. The package
therefore supports immediate plotting of stored scalar statistics and
reproduction of the raw simulations, but it does not pretend that all
large-scale results have been independently recomputed during packaging.

## Numerical interpretation

The observed A/FPT and fixed-mode outputs can share random streams. Equal
white controls can recur under different labels. Tail stages are cumulative,
timesteps reuse seed keys, and observations at $N=2,6,10$ come from the same
paths. Neither job counts nor file counts should be used to increase the
claimed independent ensemble size.

The tail estimator has its own independent white calibration and pooled
centering convention. Old per-seed tail ratios are not substituted for the
pooled Figure 5 table.

Some finest-step small-$\tau_c$ tail intervals remain slightly wider than the
original precision target. The preserved extension planner stops globally
once its maximum level is reached; it does not certify target attainment
for every case. See REPRODUCING.md and the archived extension_plan.json files.

## Future changes

Create a new source version and a new output directory when changing an
engine or a scientific configuration. Record the previous release, change,
seeds, environment and resulting checksums. Replotting a saved table can be
done independently, provided its identity and estimator definition remain
visible in the plot provenance.

The top-level CC BY 4.0 notice applies to the project's original work.
Dependency licenses are separate. No third-party articles, downloaded
libraries, credentials or private cluster paths are bundled.
