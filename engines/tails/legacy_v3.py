# -*- coding: utf-8 -*-
"""
Verified two-parameter stochastic-inflation model with an OU versus
Mahbub--De kernel comparison.

Main features
-------------
1) Centralized global parameter block for easy tuning of B0, tau_c values, realizations,
   step size, total duration, seeds, and model choices.
2) Automatic scan over tau_c values, including the white-noise reference tau_c = 0.
3) Comparison plots for
   - skewness and excess kurtosis of phi and zeta
   - PDF slices of phi and zeta at selected times
   - increment autocorrelation as direct memory diagnostic
   - inflation-duration distributions with stop_at_end=True
4) Uses a plateau potential with a strict separation between the effective
   gauge-drift closure beta_eff and the colored-source amplitude B0.
5) Initializes the OU source in its stationary distribution and integrates
   the OU forcing exactly over every numerical time step.
6) Implements the full Mahbub--De sech^2 kernel through a stationary rational
   spectral cascade, normalized to the same integrated strength B0^2 as OU.
7) Provides a dedicated paper campaign comparing only d_JS, R3, and the
   white-reference Q_0.99 ratio at N approximately 2 and 10.

Conventions
-----------
- tau_c = 0 with use_colored_noise=False corresponds to additive white noise B0 dW.
- tau_c > 0 with use_colored_noise=True corresponds to additive OU colored noise eta dN,
  where eta has exponential correlation time tau_c.
- source_kernel="mahbub_de" uses
      C_n(Delta N) = B0^2 n / (2[cosh(n Delta N)+1]),
  with n=2/tau_c, so tau_c is the matched integrated correlation time.
- The standard vacuum noise H(phi)/(2 pi) remains white and Markovian.
- beta_eff affects only the deterministic drift.  B0 affects only the
  additive sourced-noise channel; no beta-dependent diffusion is included.
"""

import argparse
import os
import csv
import json
import io
import numpy as np
# NumPy < 2.0 exposes the trapezoidal rule as ``trapz`` rather than
# ``trapezoid``.  Keep one compatibility alias and use it everywhere below;
# this is needed on the cluster's Python 3.6 / NumPy 1.19 environment.
_trapezoid = getattr(np, "trapezoid", np.trapz)
import matplotlib
if os.environ.get("DISPLAY", "") == "":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from scipy.stats import gaussian_kde
except Exception:
    gaussian_kde = None

try:
    from scipy.linalg import solve_discrete_lyapunov
except Exception:
    solve_discrete_lyapunov = None

# ============================================================
# Global controls
# ============================================================
MODEL_VERSION = "3.0-betaeff-B0-OU-vs-MahbubDe"
Mpl = 1.0
m = 1e-6
H0 = 5e-4
V0 = 1e-10
plateau_a = np.sqrt(2.0 / 3.0) / Mpl

# --- central scan controls ---
POTENTIAL = "plateau"
PHI0 = 5.5
USE_VARIABLE_H = True
BETA_EFF = 5.0            # phenomenological drift-closure parameter only
B0 = 1e-2                 # integrated amplitude of the colored sourced noise

# Correct OU normalization.  When True, tau_c>0 uses
#   <eta(N) eta(N')> = B0^2/(2 tau_c) exp(-|N-N'|/tau_c),
# so eta dN -> B0 dW in the tau_c -> 0 white-noise limit.
COLORED_OU_MATCH_WHITE_LIMIT = True
OU_STATIONARY_INITIALIZATION = True
EXACT_INTEGRATED_OU_KICK = True
TAU_C_VALUES = [0.0, 0.01, 0.05, 0.2, 0.5, 1.0]
DEFAULT_DN = 2e-5
DEFAULT_NTOT = 12.0
# For a quick EPJC diagnostic test use 1 seed and M=1e4.
# For production, increase to 5e4--2e5 and/or add more seeds.
DEFAULT_REALIZATIONS = 50000
SEEDS = [12345, 23456, 34567, 45678, 56789]

# zeta diagnostics:
#   ZETA_MAP = "integral" uses nonlinear separate-universe delta-N map
#       zeta_i = N_rem(phi_i) - N_rem(phi_cl).
#   ZETA_MAP = "taylor" keeps the older local Taylor proxy.
ZETA_MAP = "integral"
ZETA_NONLINEAR = True
ZETA_REFERENCE = "classical"
ZETA_MEAN_SUBTRACT = True
NREM_GRID_SIZE = 12000
NREM_PHI_PAD = 3.0
ZETA_TAIL_NU_THRESHOLDS = [2.0, 3.0, 4.0]
SAVE_DIAGNOSTIC_TABLES = True
DIAGNOSTIC_OUTPUT_DIR = "diagnostics_betaeff_B0_v3_OU_MahbubDe"
# Full paths at dN=2e-5 are expensive (600,000 values/path).  Production
# campaigns do not need them; set this above zero only for a small visual test.
N_PLOT_PATHS = 0
MOMENT_DIAGNOSTIC_STRIDE = 50
PDF_TIMES = [2.0, 6.0, 10.0]
PDF_BINS = 120
# Jensen-Shannon information-geometric diagnostics.
# JS_DIAGNOSTIC_BINS can differ from PDF_BINS if you want smoother/stabler
# information-distance estimates.
JS_DIAGNOSTIC_BINS = 120
JS_Q_LOW = 0.001
JS_Q_HIGH = 0.999
JS_EPS = 1e-15

# White-reference tail diagnostics compare every colored-noise PDF against
# thresholds measured in units of the white-noise mean and standard deviation.
# This preserves physically relevant broadening relative to the Markovian baseline,
# unlike per-case standardization which mostly tests shape after rescaling.
WHITE_REF_TAIL_NU_THRESHOLDS = [2.0, 3.0, 4.0]
REFERENCE_QUANTILE_PROBS = [0.95, 0.99, 0.995]
SURVIVAL_X_GRID = np.linspace(0.0, 5.0, 101)

# Source-increment ACF controls.  The stride is chosen from a physical interval
# in e-fold time, so convergence runs with different dN use the same ACF grid.
COMPUTE_INCREMENT_ACF = True
COMPUTE_INCREMENT_ACF_DURATION_RUNS = False
ACF_SAMPLE_INTERVAL_N = 0.01
ACF_MAX_LAG_N = 3.0
MAX_ACF_SAMPLES = 128
DURATION_BINS = 200
TAIL_PROBS = [0.95, 0.99]
WASSERSTEIN_GRID = 2001

# Mahbub--De full-kernel comparison.  The exact spectrum is
#
#   S_n(omega)/B0^2 = (pi*omega/n)/sinh(pi*omega/n)
#                    = product_{j>=1} [1 + (omega/(j*n))^2]^{-1}.
#
# We realize the first MAHBUB_DE_BASE_ORDER poles as a cascade and replace the
# remaining infinite product by one closure pole.  Its initial analytic rate
# matches the O(omega^2) spectral tail; by default it is then calibrated so the
# discrete cascade also has the exact C(0), hence the exact tau_int.  With the
# default order this gives about 0.27% covariance L2 error while keeping both
# integrated strength B0^2 and tau_int exact.  The comparison is CLI opt-in.
MAHBUB_DE_BASE_ORDER = 8
MAHBUB_DE_USE_TAIL_POLE = True
MAHBUB_DE_CALIBRATE_TAIL_TO_C0 = True
MAHBUB_DE_TAU_INT_VALUES = [0.2, 1.0]  # n=10 and n=2
MAHBUB_DE_REPORT_TIMES = [2.0, 10.0]
MAHBUB_DE_REALIZATIONS = 50000
# Match the effective H1 statistics: 5e4 realizations x 10 seeds = 5e5/case.
MAHBUB_DE_SEEDS = [
    12345, 23456, 34567, 45678, 56789,
    67890, 78901, 89012, 90123, 11223,
]
MAHBUB_DE_OUTPUT_DIR = "diagnostics_betaeff_B0_v3_Mahbub_De"
MAHBUB_DE_Q_PROB = 0.99
MAHBUB_DE_R_THRESHOLD = 3.0

# high-resolution duration-PDF controls
DURATION_KDE_POINTS = 600
DURATION_KDE_BW_SCALE = 0.85
DURATION_ADD_JITTER = True
DURATION_JITTER_SCALE = 0.5
SAVE_PUBLICATION_FIGURE = True
PUBLICATION_FIGURE_NAME = "duration_kde_delta_tailmetrics.png"

# plotting / output controls
SHOW_INDIVIDUAL_CASE_PLOTS = False
LINEWIDTH = 2.0
ALPHA_BAND = 0.18

PARALLEL = True


def _available_process_workers():
    """Honor the Slurm allocation and avoid process oversubscription."""
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus is not None:
        try:
            return max(1, int(slurm_cpus))
        except ValueError:
            raise ValueError(
                f"Invalid SLURM_CPUS_PER_TASK={slurm_cpus!r}; expected an integer"
            )
    return max(1, (os.cpu_count() or 1) - 3)


N_WORKERS = _available_process_workers()

# Optional beta_eff drift-closure sensitivity test.  The sourced-noise amplitude
# remains B0 and is never inferred from beta_eff in this model.
RUN_BETA_CLOSURE_TEST = False
BETA_TEST_TAU_C_VALUES = [0.0, 0.05]
BETA_TEST_REALIZATIONS = DEFAULT_REALIZATIONS
BETA_TEST_SEEDS = SEEDS
BETA_TEST_CASES = [
    {"label": "betaeff0", "beta_eff": 0.0},
    {"label": "betaeff5", "beta_eff": 5.0},
    # Exploratory regime: the drift closure is extremely small for V0=1e-10
    # and beta_eff=5.  This is a stress test, not a fiducial physics claim.
    # These cases are useful only as sensitivity tests, not as fiducial physics claims.
    {"label": "betaeff5000", "beta_eff": 5000.0},
]

# ============================================================
# Campaign suite controls
# ============================================================
# Set RUN_CAMPAIGN_SUITE=True to run Campaigns A, B, and C in one script call.
# The campaign runner parallelizes over all (case, tau_c, seed) jobs inside each
# campaign, so increasing N_WORKERS can use more than five CPUs. This is more
# efficient than the legacy per-case seed parallelization.
RUN_CAMPAIGN_SUITE = True
RUN_LEGACY_MAIN_AFTER_CAMPAIGNS = False
CAMPAIGN_N_WORKERS = min(25, N_WORKERS)
CAMPAIGN_SAVE_FIGURES = True
CAMPAIGN_CLOSE_FIGURES = True

# Campaign C: main finite-memory production run.
# This is the main paper campaign: finite-memory source at fixed beta_eff.
CAMPAIGN_C_REALIZATIONS = DEFAULT_REALIZATIONS
CAMPAIGN_C_SEEDS = SEEDS
CAMPAIGN_C_TAU_C_VALUES = [0.0, 0.01, 0.05, 0.2]

# Campaign D: additive-noise amplitude sensitivity.
# These are additional finite-memory tau scans with alternative B0 values. They test
# whether the tail broadening and information-distance results scale with source
# amplitude rather than being tied to one fiducial B0 choice.
RUN_CAMPAIGN_D_B0_SENSITIVITY = True
CAMPAIGN_D_REALIZATIONS = DEFAULT_REALIZATIONS
CAMPAIGN_D_SEEDS = SEEDS
CAMPAIGN_D_TAU_C_VALUES = [0.0, 0.01, 0.05, 0.2]
CAMPAIGN_D_B0_VALUES = [5e-3, 2e-2]

# Optional Campaign E: longer tau_c scan at the fiducial amplitude.
# Keep disabled by default. Enable if you want a smoother tau_c curve after the
# main production/amplitude runs are complete.
RUN_CAMPAIGN_E_EXTENDED_TAU_SCAN = True
CAMPAIGN_E_REALIZATIONS = DEFAULT_REALIZATIONS
CAMPAIGN_E_SEEDS = SEEDS
CAMPAIGN_E_B0 = 1e-2
CAMPAIGN_E_TAU_C_VALUES = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

# Campaign B: beta_eff drift stress test. These large values are not fiducial
# claims; they show where the drift closure becomes dynamically visible.
CAMPAIGN_B_REALIZATIONS = DEFAULT_REALIZATIONS
CAMPAIGN_B_SEEDS = SEEDS
CAMPAIGN_B_TAU_C_VALUES = [0.0]
CAMPAIGN_B_CASES = [
    {"label": "betaeff0", "beta_eff": 0.0},
    {"label": "betaeff5", "beta_eff": 5.0},
    {"label": "betaeff5000", "beta_eff": 5000.0},
    {"label": "betaeff50000", "beta_eff": 50000.0},
]

CAMPAIGN_SUITE = [
    {
        "label": "campaign_C_finite_memory",
        "kind": "tau_scan",
        "description": "Main finite-memory run: B0=1e-2, beta_eff=5.",
        "B0": 1e-2,
        "tau_c_values": CAMPAIGN_C_TAU_C_VALUES,
        "realizations": CAMPAIGN_C_REALIZATIONS,
        "seeds": CAMPAIGN_C_SEEDS,
        "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
        "run_duration": False,
        "enabled": True,
    },
    # Campaign D entries are appended programmatically below so that changing
    # CAMPAIGN_D_B0_VALUES automatically creates one separate tau scan per B0.
    {
        "label": "campaign_E_extended_tau_fiducial",
        "kind": "tau_scan",
        "description": "Optional extended tau_c scan at fiducial B0=1e-2.",
        "B0": CAMPAIGN_E_B0,
        "tau_c_values": CAMPAIGN_E_TAU_C_VALUES,
        "realizations": CAMPAIGN_E_REALIZATIONS,
        "seeds": CAMPAIGN_E_SEEDS,
        "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
        "run_duration": False,
        "enabled": RUN_CAMPAIGN_E_EXTENDED_TAU_SCAN,
    },
    {
        "label": "campaign_B_beta_eff_stress",
        "kind": "beta_scan",
        "description": "Beta drift stress test with B0=0.",
        "B0": 0.0,
        "tau_c_values": CAMPAIGN_B_TAU_C_VALUES,
        "realizations": CAMPAIGN_B_REALIZATIONS,
        "seeds": CAMPAIGN_B_SEEDS,
        "cases": CAMPAIGN_B_CASES,
        "run_duration": False,
        "enabled": True,
    },
]


# ============================================================
# Paper-production override: corrected OU normalization
# ============================================================
# This production configuration is intended for the final paper run after the
# analytical OU benchmark fixed the colored-noise normalization.  It runs one
# high-statistics, extended-tau campaign only.  The older beta and B0 scans are
# preserved above for reference, but disabled by default here.
PAPER_PRODUCTION_CORRECTED_OU = False
if PAPER_PRODUCTION_CORRECTED_OU:
    RUN_CAMPAIGN_SUITE = True
    RUN_LEGACY_MAIN_AFTER_CAMPAIGNS = False
    RUN_CAMPAIGN_D_B0_SENSITIVITY = False
    RUN_CAMPAIGN_E_EXTENDED_TAU_SCAN = False
    RUN_BETA_CLOSURE_TEST = False
    DEFAULT_REALIZATIONS = 50000
    CAMPAIGN_N_WORKERS = min(25, N_WORKERS)
    CAMPAIGN_C_REALIZATIONS = DEFAULT_REALIZATIONS
    CAMPAIGN_C_SEEDS = SEEDS
    CAMPAIGN_C_TAU_C_VALUES = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    CAMPAIGN_SUITE = [
        {
            "label": "campaign_P_corrected_OU_high_statistics",
            "kind": "tau_scan",
            "description": (
                "Paper production: corrected OU normalization, B0=1e-2, "
                "beta_eff=5, extended tau_c scan."
            ),
            "B0": 1e-2,
            "tau_c_values": CAMPAIGN_C_TAU_C_VALUES,
            "realizations": CAMPAIGN_C_REALIZATIONS,
            "seeds": CAMPAIGN_C_SEEDS,
            "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
            "run_duration": False,
            "enabled": True,
        }
    ]



# ============================================================
# Recommended follow-up validation campaigns for the paper
# ============================================================
# This block replaces the single production campaign with a compact set of
# corrected-OU validation runs requested after the high-statistics paper scan.
# It includes:
#   N: numerical dN convergence at fixed B0=1e-2,
#   B0: corrected amplitude sensitivity,
#   T: optional high-statistics tail confirmation.
# The expensive high-statistics tail confirmation is disabled by default.
RECOMMENDED_VALIDATION_CAMPAIGNS = False
RUN_RECOMMENDED_NUMERICAL_CONVERGENCE = True
RUN_RECOMMENDED_B0_SENSITIVITY = True
RUN_RECOMMENDED_TAIL_CONFIRMATION = False

# Numerical convergence: cheap enough to run with 20--25 workers.
RECOMMENDED_CONV_REALIZATIONS = 10000
RECOMMENDED_CONV_SEEDS = SEEDS
RECOMMENDED_CONV_DN_VALUES = [4e-5, 2e-5, 1e-5]
RECOMMENDED_CONV_TAU_C_VALUES = [0.0, 0.05, 0.2, 1.0]

# Corrected B0 sensitivity: tests whether finite-memory suppression is robust
# under the noise-amplitude choice after correcting the OU normalization.
RECOMMENDED_B0_REALIZATIONS = DEFAULT_REALIZATIONS
RECOMMENDED_B0_SEEDS = SEEDS
RECOMMENDED_B0_VALUES = [5e-3, 1e-2, 2e-2]
RECOMMENDED_B0_TAU_C_VALUES = [0.0, 0.2, 1.0]

# Optional higher-statistics tail confirmation. Enable only if you want smaller
# error bars in 3-sigma tails; do not base the paper on 4-sigma tails unless this
# or an even larger run is performed.
RECOMMENDED_TAIL_REALIZATIONS = 100000
RECOMMENDED_TAIL_SEEDS = SEEDS
RECOMMENDED_TAIL_TAU_C_VALUES = [0.0, 0.2, 0.5, 1.0]

# Less crowded PDF-difference plots for paper figures.
SELECTED_PDF_DIFFERENCE_TAU_C_VALUES = [0.05, 0.2, 1.0]
SELECTED_PDF_DIFFERENCE_TIMES = PDF_TIMES

if RECOMMENDED_VALIDATION_CAMPAIGNS:
    RUN_CAMPAIGN_SUITE = True
    RUN_LEGACY_MAIN_AFTER_CAMPAIGNS = False
    RUN_CAMPAIGN_D_B0_SENSITIVITY = False
    RUN_CAMPAIGN_E_EXTENDED_TAU_SCAN = False
    RUN_BETA_CLOSURE_TEST = False
    CAMPAIGN_N_WORKERS = min(25, N_WORKERS)
    CAMPAIGN_SUITE = [
        {
            "label": "campaign_N_corrected_OU_dN_convergence",
            "kind": "dn_scan",
            "description": (
                "Corrected-OU numerical convergence: dN scan at B0=1e-2 "
                "for tau_c=0,0.05,0.2,1.0."
            ),
            "B0": 1e-2,
            "dN_values": RECOMMENDED_CONV_DN_VALUES,
            "tau_c_values": RECOMMENDED_CONV_TAU_C_VALUES,
            "realizations": RECOMMENDED_CONV_REALIZATIONS,
            "seeds": RECOMMENDED_CONV_SEEDS,
            "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
            "run_duration": False,
            "enabled": RUN_RECOMMENDED_NUMERICAL_CONVERGENCE,
        },
        {
            "label": "campaign_B0_corrected_OU_sensitivity",
            "kind": "b0_scan",
            "description": (
                "Corrected-OU B0 sensitivity: B0=5e-3,1e-2,2e-2 "
                "with tau_c=0,0.2,1.0."
            ),
            "B0_values": RECOMMENDED_B0_VALUES,
            "tau_c_values": RECOMMENDED_B0_TAU_C_VALUES,
            "realizations": RECOMMENDED_B0_REALIZATIONS,
            "seeds": RECOMMENDED_B0_SEEDS,
            "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
            "run_duration": False,
            "enabled": RUN_RECOMMENDED_B0_SENSITIVITY,
        },
        {
            "label": "campaign_T_corrected_OU_tail_confirmation",
            "kind": "tau_scan",
            "description": (
                "Optional corrected-OU high-statistics tail confirmation: "
                "100k realizations/seed for selected tau_c."
            ),
            "B0": 1e-2,
            "tau_c_values": RECOMMENDED_TAIL_TAU_C_VALUES,
            "realizations": RECOMMENDED_TAIL_REALIZATIONS,
            "seeds": RECOMMENDED_TAIL_SEEDS,
            "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
            "run_duration": False,
            "enabled": RUN_RECOMMENDED_TAIL_CONFIRMATION,
        },
    ]



# ============================================================
# High-statistics confirmation campaigns for final paper claims
# ============================================================
# Use this block when the convergence and B0-sensitivity scans above have already
# identified the relevant parameter range, and the remaining goal is to reduce
# Monte-Carlo uncertainty in the key tail/quantile statements.
#
# Strategy:
#   - keep realizations per worker moderate to avoid memory pressure;
#   - increase total statistics primarily by adding independent seeds;
#   - focus only on tau_c values that are used in the manuscript figures/tables.
#
# Effective sample size per case is
#   HIGHSTAT_REALIZATIONS_PER_SEED * len(HIGHSTAT_SEEDS).
# With the defaults below this is 5e5 samples per case.
RUN_HIGHSTAT_PAPER_CONFIRMATION_CAMPAIGNS = True
HIGHSTAT_REALIZATIONS_PER_SEED = 50000
HIGHSTAT_SEEDS = [
    12345, 23456, 34567, 45678, 56789,
    67890, 78901, 89012, 90123, 11223,
]

# Fiducial high-statistics run.  This should be the main final production run
# for paper statements about finite-memory suppression/narrowing.
RUN_HIGHSTAT_FIDUCIAL_TAU_SCAN = True
HIGHSTAT_FIDUCIAL_B0 = 1e-2
HIGHSTAT_FIDUCIAL_TAU_C_VALUES = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]

# Amplitude robustness at high statistics.  These two additional amplitudes
# bracket the fiducial B0=1e-2 case and test whether the relative quantile and
# tail ratios are robust while absolute distances such as W1 scale with B0.
RUN_HIGHSTAT_B0_EDGE_SCAN = True
HIGHSTAT_B0_EDGE_VALUES = [5e-3, 2e-2]
HIGHSTAT_B0_EDGE_TAU_C_VALUES = [0.0, 0.2, 1.0]

# Optional ultra-high-statistics two-point confirmation.  Enable only if the
# 3-sigma tail error bars are still too large after the 5e5-sample campaigns.
# With the defaults this gives 1e6 samples for tau_c=0 and tau_c=1 at B0=1e-2.
RUN_ULTRAHIGHSTAT_TWO_POINT_CHECK = True
ULTRAHIGHSTAT_REALIZATIONS_PER_SEED = 100000
ULTRAHIGHSTAT_SEEDS = HIGHSTAT_SEEDS
ULTRAHIGHSTAT_TAU_C_VALUES = [0.0, 1.0]

if RUN_HIGHSTAT_PAPER_CONFIRMATION_CAMPAIGNS:
    RUN_CAMPAIGN_SUITE = True
    RUN_LEGACY_MAIN_AFTER_CAMPAIGNS = False
    RUN_CAMPAIGN_D_B0_SENSITIVITY = False
    RUN_CAMPAIGN_E_EXTENDED_TAU_SCAN = False
    RUN_BETA_CLOSURE_TEST = False
    CAMPAIGN_N_WORKERS = min(25, N_WORKERS)
    CAMPAIGN_SUITE = [
        {
            "label": "campaign_H1_highstat_fiducial_tau_scan",
            "kind": "tau_scan",
            "description": (
                "High-statistics corrected-OU fiducial scan: B0=1e-2, "
                "10 independent seeds, selected tau_c values for final paper figures."
            ),
            "B0": HIGHSTAT_FIDUCIAL_B0,
            "tau_c_values": HIGHSTAT_FIDUCIAL_TAU_C_VALUES,
            "realizations": HIGHSTAT_REALIZATIONS_PER_SEED,
            "seeds": HIGHSTAT_SEEDS,
            "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
            "run_duration": False,
            "enabled": RUN_HIGHSTAT_FIDUCIAL_TAU_SCAN,
        },
        {
            "label": "campaign_H2_highstat_B0_edge_sensitivity",
            "kind": "b0_scan",
            "description": (
                "High-statistics corrected-OU amplitude robustness scan: "
                "B0=5e-3 and 2e-2, tau_c=0,0.2,1.0."
            ),
            "B0_values": HIGHSTAT_B0_EDGE_VALUES,
            "tau_c_values": HIGHSTAT_B0_EDGE_TAU_C_VALUES,
            "realizations": HIGHSTAT_REALIZATIONS_PER_SEED,
            "seeds": HIGHSTAT_SEEDS,
            "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
            "run_duration": False,
            "enabled": RUN_HIGHSTAT_B0_EDGE_SCAN,
        },
        {
            "label": "campaign_H3_ultrahighstat_two_point_check",
            "kind": "tau_scan",
            "description": (
                "Optional ultra-high-statistics corrected-OU two-point check: "
                "B0=1e-2, tau_c=0 and 1 only."
            ),
            "B0": HIGHSTAT_FIDUCIAL_B0,
            "tau_c_values": ULTRAHIGHSTAT_TAU_C_VALUES,
            "realizations": ULTRAHIGHSTAT_REALIZATIONS_PER_SEED,
            "seeds": ULTRAHIGHSTAT_SEEDS,
            "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
            "run_duration": False,
            "enabled": RUN_ULTRAHIGHSTAT_TWO_POINT_CHECK,
        },
    ]

_PROFILE_FLAGS = {
    "paper_production": PAPER_PRODUCTION_CORRECTED_OU,
    "recommended_validation": RECOMMENDED_VALIDATION_CAMPAIGNS,
    "highstat_confirmation": RUN_HIGHSTAT_PAPER_CONFIRMATION_CAMPAIGNS,
}
if sum(bool(v) for v in _PROFILE_FLAGS.values()) > 1:
    raise ValueError(
        "Select at most one campaign profile: "
        + ", ".join(k for k, v in _PROFILE_FLAGS.items() if v)
    )

def _safe_float_label(x):
    """Filesystem-safe float label, e.g. 0.005 -> 5e-03."""
    return ("%.3g" % float(x)).replace(".", "p").replace("-", "m")


def build_campaign_suite():
    """Return the active campaign list, including optional amplitude scans."""
    suite = [c for c in CAMPAIGN_SUITE if c.get("enabled", True)]

    if RUN_CAMPAIGN_D_B0_SENSITIVITY:
        d_campaigns = []
        for b0_val in CAMPAIGN_D_B0_VALUES:
            d_campaigns.append({
                "label": f"campaign_D_B0_{_safe_float_label(b0_val)}",
                "kind": "tau_scan",
                "description": f"B0 amplitude sensitivity: B0={b0_val:g}, beta_eff=5.",
                "B0": float(b0_val),
                "tau_c_values": CAMPAIGN_D_TAU_C_VALUES,
                "realizations": CAMPAIGN_D_REALIZATIONS,
                "seeds": CAMPAIGN_D_SEEDS,
                "cases": [{"label": "betaeff5", "beta_eff": 5.0}],
                "run_duration": False,
                "enabled": True,
            })
        # Place B0-sensitivity scans immediately after the main Campaign C.
        insert_after = 1
        suite = suite[:insert_after] + d_campaigns + suite[insert_after:]

    return suite

# ============================================================
# Potentials and background functions
# ============================================================
def V(phi, potential="quadratic"):
    phi = np.asarray(phi)
    if potential == "quadratic":
        return 0.5 * m**2 * phi**2
    if potential == "plateau":
        x = np.exp(-plateau_a * phi)
        return V0 * (1.0 - x)**2
    raise ValueError(f"Unknown potential: {potential}")


def Vp(phi, potential="quadratic"):
    phi = np.asarray(phi)
    if potential == "quadratic":
        return m**2 * phi
    if potential == "plateau":
        x = np.exp(-plateau_a * phi)
        return 2.0 * V0 * plateau_a * x * (1.0 - x)
    raise ValueError(f"Unknown potential: {potential}")


def Vpp(phi, potential="quadratic"):
    phi = np.asarray(phi)
    if potential == "quadratic":
        return np.full_like(phi, m**2, dtype=float)
    if potential == "plateau":
        x = np.exp(-plateau_a * phi)
        return 2.0 * V0 * plateau_a**2 * (2.0 * x**2 - x)
    raise ValueError(f"Unknown potential: {potential}")


def H_of_phi(phi, potential="quadratic"):
    H2 = np.maximum(V(phi, potential=potential) / (3.0 * Mpl**2), 0.0)
    return np.sqrt(H2)


def epsilon_V(phi, potential="quadratic"):
    VV = np.maximum(V(phi, potential=potential), 1e-300)
    return 0.5 * Mpl**2 * (Vp(phi, potential=potential) / VV) ** 2


# ============================================================
# Drift and diffusion
# ============================================================
def gauge_backreaction_force(H, beta_eff):
    """Phenomenological mean gauge backreaction used only in the drift."""
    return (beta_eff**2 * H**4) / Mpl


def vacuum_diffusion_sq_N(H):
    """Standard white inflaton-vacuum diffusion in e-fold time."""
    return (H**2) / (4.0 * np.pi**2)


def drift_A(phi, beta_eff, use_variable_H, H0, potential):
    phi = np.asarray(phi)
    H = H_of_phi(phi, potential=potential) if use_variable_H else H0
    H2 = np.maximum(H**2, 1e-60)
    return -(Vp(phi, potential=potential) / (3.0 * H2)) + gauge_backreaction_force(H, beta_eff) / (3.0 * H2)


def vacuum_diffusion_sq_phi(phi, use_variable_H, H0, potential):
    phi = np.asarray(phi)
    if use_variable_H:
        H = H_of_phi(phi, potential=potential)
        return vacuum_diffusion_sq_N(H)
    val = vacuum_diffusion_sq_N(H0)
    return np.full_like(phi, val, dtype=float)


# ============================================================
# delta-N map, curvature proxy, and higher moments
# ============================================================
def find_phi_end(potential="quadratic", phi_min=1e-6, phi_max=50.0, n_grid=200000):
    """Return phi_end defined by epsilon_V(phi_end)=1 on a monotonic grid.

    For the plateau potential and the chosen initial condition this is a robust
    grid-based solve. If there are several crossings, the largest crossing below
    the initial field is usually the relevant slow-roll end point.
    """
    grid = np.linspace(phi_min, phi_max, n_grid)
    eps = epsilon_V(grid, potential=potential)
    f = eps - 1.0
    idx = np.where(np.signbit(f[:-1]) != np.signbit(f[1:]))[0]
    if idx.size == 0:
        # fallback: nearest point to epsilon=1
        return float(grid[np.argmin(np.abs(f))])
    j = idx[0]
    # linear interpolation of f=0
    x0, x1 = grid[j], grid[j + 1]
    y0, y1 = f[j], f[j + 1]
    return float(x0 - y0 * (x1 - x0) / (y1 - y0 + 1e-300))


def build_Nrem_interpolator(phi0, beta_eff, use_variable_H, H0, potential,
                            phi_end=None, phi_pad=NREM_PHI_PAD,
                            n_grid=NREM_GRID_SIZE):
    """Build N_rem(phi)=int_{phi_end}^{phi} dpsi/[-A(psi)].

    This is the nonlinear separate-universe delta-N mapping used in the paper.
    Values outside the interpolation interval are clipped; the clipping fraction
    is reported later by the tail diagnostics if it becomes relevant.
    """
    if phi_end is None:
        phi_end = find_phi_end(potential=potential, phi_max=max(50.0, phi0 + phi_pad + 5.0))
    phi_max = max(phi0 + phi_pad, phi_end + 1e-3)
    grid = np.linspace(phi_end, phi_max, n_grid)
    A = drift_A(grid, beta_eff, use_variable_H, H0, potential=potential)
    denom = -A
    # Avoid singular values while preserving sign warnings.
    bad = (~np.isfinite(denom)) | (np.abs(denom) < 1e-300)
    if np.any(bad):
        denom[bad] = np.sign(denom[~bad][0]) * 1e-300 if np.any(~bad) else 1e-300
    if np.any(denom <= 0):
        print("Warning: N_rem integrand has non-positive values; check drift sign and field range.")
    integrand = 1.0 / denom
    dphi = np.diff(grid)
    increments = 0.5 * (integrand[:-1] + integrand[1:]) * dphi
    Nrem = np.concatenate([[0.0], np.cumsum(increments)])
    return {
        "phi_grid": grid,
        "Nrem_grid": Nrem,
        "phi_end": float(phi_end),
        "phi_min": float(grid[0]),
        "phi_max": float(grid[-1]),
    }


def eval_Nrem(phi, nrem):
    phi = np.asarray(phi)
    return np.interp(phi, nrem["phi_grid"], nrem["Nrem_grid"],
                     left=nrem["Nrem_grid"][0], right=nrem["Nrem_grid"][-1])


def integrate_classical_phi(phi0, steps, dN, beta_eff, use_variable_H, H0, potential):
    """Deterministic reference trajectory phi_cl' = A(phi_cl)."""
    phi_cl = np.empty(steps, dtype=float)
    val = float(phi0)
    for k in range(steps):
        val = val + float(drift_A(val, beta_eff, use_variable_H, H0, potential=potential)) * dN
        phi_cl[k] = val
    return phi_cl


def zeta_from_integral_deltaN(phi_samples, phi_ref, nrem, mean_subtract=True):
    """Nonlinear separate-universe proxy: zeta=N_rem(phi)-N_rem(phi_ref)."""
    zeta = eval_Nrem(phi_samples, nrem) - float(eval_Nrem(phi_ref, nrem))
    if mean_subtract:
        zeta = zeta - np.mean(zeta)
    return zeta


def zeta_linear_from_drift(phi_samples, phi_ref, beta_eff, use_variable_H, H0, potential,
                           mean_subtract=True):
    """Linear slow-roll proxy zeta = -delta_phi/A(phi_ref)."""
    Aref = float(drift_A(phi_ref, beta_eff, use_variable_H, H0, potential=potential))
    zeta = -(np.asarray(phi_samples) - phi_ref) / (Aref + np.sign(Aref) * 1e-300)
    if mean_subtract:
        zeta = zeta - np.mean(zeta)
    return zeta


# Older local Taylor proxy retained as a consistency option.
def Nphi(phi, potential="quadratic"):
    phi = np.asarray(phi)
    Vv = V(phi, potential=potential)
    Vpv = np.maximum(np.abs(Vp(phi, potential=potential)), 1e-300)
    return Vv / (Mpl**2 * Vpv)


def Nphiphi(phi, potential="quadratic"):
    phi = np.asarray(phi)
    Vv = V(phi, potential=potential)
    Vpv = Vp(phi, potential=potential)
    Vppv = Vpp(phi, potential=potential)
    denom = Mpl**2 * np.maximum(Vpv**2, 1e-300)
    return (Vpv**2 - Vv * Vppv) / denom


def zeta_from_deltaN(phi_samples, phi_ref, potential="quadratic", nonlinear=True, mean_subtract=True):
    phi_samples = np.asarray(phi_samples)
    dphi = phi_samples - phi_ref
    N1 = float(np.squeeze(Nphi(np.array([phi_ref]), potential=potential)))
    zeta = N1 * dphi
    if nonlinear:
        N2 = float(np.squeeze(Nphiphi(np.array([phi_ref]), potential=potential)))
        quad = dphi**2
        if mean_subtract:
            quad = quad - np.mean(quad)
        zeta = zeta + 0.5 * N2 * quad
    if mean_subtract:
        zeta = zeta - np.mean(zeta)
    return zeta


def standardized(x):
    x = np.asarray(x, dtype=float)
    s = np.std(x, ddof=1)
    if not np.isfinite(s) or s <= 0.0:
        return x * 0.0
    return (x - np.mean(x)) / s


def safe_skewness(x):
    x = np.asarray(x)
    xc = x - np.mean(x)
    s2 = np.mean(xc**2)
    if s2 <= 0.0:
        return 0.0
    s = np.sqrt(s2)
    return np.mean((xc / s) ** 3)


def safe_excess_kurtosis(x):
    x = np.asarray(x)
    xc = x - np.mean(x)
    s2 = np.mean(xc**2)
    if s2 <= 0.0:
        return 0.0
    return np.mean((xc**2 / s2) ** 2) - 3.0


def autocorr_ensemble(x, max_lag):
    """ACF pooled over time and independent realizations.

    Pooling avoids the strong finite-record downward bias produced by
    subtracting a separate time mean from every short realization.
    ``x`` has shape (sampled times, realizations).
    """
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    variance = np.mean(x**2)
    if variance <= 0.0:
        out = np.zeros(max_lag + 1)
        out[0] = 1.0
        return out
    out = np.empty(max_lag + 1)
    out[0] = 1.0
    for lag in range(1, max_lag + 1):
        out[lag] = np.mean(x[:-lag, :] * x[lag:, :]) / variance
    return out


# ============================================================
# Langevin Monte Carlo with white or colored additive noise
# ============================================================
def mahbub_de_covariance(delta_N, n, B0):
    """Full Mahbub--De source covariance with integral B0**2.

    C_n(Delta N) = B0^2 n / (2[cosh(n Delta N)+1])
                 = B0^2 n / (4 cosh^2(n Delta N/2)).
    """
    delta_N = np.asarray(delta_N, dtype=float)
    x = 0.5 * float(n) * np.abs(delta_N)
    # The clipped exponential form avoids overflow for diagnostic lag grids.
    exp_minus_2x = np.exp(-2.0 * np.minimum(x, 350.0))
    sech2 = 4.0 * exp_minus_2x / (1.0 + exp_minus_2x) ** 2
    return float(B0) ** 2 * float(n) * sech2 / 4.0


def mahbub_de_spectrum(omega, n, B0):
    """Two-sided Fourier spectrum of :func:`mahbub_de_covariance`."""
    omega = np.asarray(omega, dtype=float)
    x = np.pi * omega / float(n)
    ratio = np.ones_like(x)
    mask = np.abs(x) > 1e-8
    ratio[mask] = x[mask] / np.sinh(np.clip(x[mask], -700.0, 700.0))
    return float(B0) ** 2 * ratio


def mahbub_de_cascade_rates(n, base_order=MAHBUB_DE_BASE_ORDER,
                            use_tail_pole=MAHBUB_DE_USE_TAIL_POLE,
                            tail_rate_factor=None):
    """Rates for a rational spectral approximation to the sech^2 kernel.

    The exact factorization is

        S_n(omega)/B0^2 = product_{j=1}^infty
                          [1 + (omega/(j n))^2]^{-1}.

    The first ``base_order`` factors are retained.  If ``use_tail_pole`` is
    true, the remaining factors are replaced by one closure pole.  Its default
    rate matches the summed inverse-square rates of the exact spectral tail;
    callers may supply a calibrated dimensionless ``tail_rate_factor``.
    """
    n = float(n)
    base_order = int(base_order)
    if n <= 0.0:
        raise ValueError("Mahbub--De n must be positive")
    if base_order < 1:
        raise ValueError("Mahbub--De cascade order must be at least one")
    j = np.arange(1, base_order + 1, dtype=float)
    rates = n * j
    if use_tail_pole:
        if tail_rate_factor is None:
            remainder = np.pi**2 / 6.0 - np.sum(1.0 / j**2)
            if remainder <= 0.0:
                raise RuntimeError("Invalid positive-product tail remainder")
            tail_rate_factor = 1.0 / np.sqrt(remainder)
        tail_rate = n * float(tail_rate_factor)
        rates = np.sort(np.concatenate([rates, [tail_rate]]))
    return rates


def _solve_stationary_discrete_covariance(L, g):
    """Solve P=L P L^T+g g^T, with a NumPy fallback if SciPy is absent."""
    Q = np.outer(g, g)
    if solve_discrete_lyapunov is not None:
        P = solve_discrete_lyapunov(L, Q)
    else:
        dim = L.shape[0]
        # np.reshape defaults to C order; this Kronecker equation is consistent
        # because vec_C(L P L^T)=(L kron L) vec_C(P).
        lhs = np.eye(dim * dim) - np.kron(L, L)
        P = np.linalg.solve(lhs, Q.reshape(-1)).reshape(dim, dim)
    return 0.5 * (P + P.T)


def _assemble_mahbub_de_discrete_cascade(rates, B0, dN):
    """Assemble transition matrices and stationary covariance for fixed rates."""
    decay = np.exp(-np.asarray(rates, dtype=float) * float(dN))
    dim = decay.size
    innovation_sigma = float(B0) * (1.0 - decay[0]) / np.sqrt(float(dN))
    L = np.zeros((dim, dim), dtype=float)
    g = np.zeros(dim, dtype=float)
    L[0, 0] = decay[0]
    g[0] = innovation_sigma
    for j in range(1, dim):
        L[j, :] = (1.0 - decay[j]) * L[j - 1, :]
        L[j, j] += decay[j]
        g[j] = (1.0 - decay[j]) * g[j - 1]
    P = _solve_stationary_discrete_covariance(L, g)
    return decay, innovation_sigma, L, g, P


def build_mahbub_de_discrete_cascade(
        n, B0, dN,
        base_order=MAHBUB_DE_BASE_ORDER,
        use_tail_pole=MAHBUB_DE_USE_TAIL_POLE,
        calibrate_tail_to_c0=MAHBUB_DE_CALIBRATE_TAIL_TO_C0):
    """Build the stationary discrete cascade used for online simulation.

    Each pole is a causal first-order low-pass filter.  The driving innovation
    is scaled so that the *discrete* zero-frequency physical spectrum is
    exactly B0**2.  Therefore the simulated covariance has the requested
    integrated strength even at finite dN.  When requested, the closure pole
    is additionally calibrated to C(0)=B0^2*n/4, which makes the integrated
    correlation time exactly 2/n for the discrete approximation.
    """
    dN = float(dN)
    if dN <= 0.0:
        raise ValueError("dN must be positive")
    n = float(n)
    analytic_rates = mahbub_de_cascade_rates(n, base_order, use_tail_pole)
    tail_rate_factor = None
    rates = analytic_rates

    if use_tail_pole and calibrate_tail_to_c0:
        target_c0_unit = n / 4.0

        def c0_residual(factor):
            trial_rates = mahbub_de_cascade_rates(
                n, base_order, True, tail_rate_factor=factor
            )
            _, _, _, _, trial_P = _assemble_mahbub_de_discrete_cascade(
                trial_rates, 1.0, dN
            )
            return float(trial_P[-1, -1] - target_c0_unit)

        low = 0.25
        high = max(float(base_order + 2), 4.0)
        f_low = c0_residual(low)
        f_high = c0_residual(high)
        while f_low * f_high > 0.0 and high < 1e4:
            high *= 2.0
            f_high = c0_residual(high)
        if f_low * f_high > 0.0:
            raise RuntimeError("Could not bracket the Mahbub--De C(0) tail calibration")
        for _ in range(55):
            middle = 0.5 * (low + high)
            f_middle = c0_residual(middle)
            if f_low * f_middle <= 0.0:
                high = middle
                f_high = f_middle
            else:
                low = middle
                f_low = f_middle
        tail_rate_factor = 0.5 * (low + high)
        rates = mahbub_de_cascade_rates(
            n, base_order, True, tail_rate_factor=tail_rate_factor
        )
    elif use_tail_pole:
        tail_candidates = [rate / n for rate in analytic_rates
                           if not np.any(np.isclose(rate / n, np.arange(1, base_order + 1)))]
        tail_rate_factor = float(tail_candidates[0]) if tail_candidates else np.nan

    # x_0[k+1] = r_0 x_0[k] + sigma z[k+1].  At zero discrete
    # frequency, sigma/(1-r_0)=B0/sqrt(dN), so dN*S_discrete(0)=B0^2.
    decay, innovation_sigma, L, g, P = _assemble_mahbub_de_discrete_cascade(
        rates, B0, dN
    )
    return {
        "n": float(n),
        "tau_int": 2.0 / float(n),
        "B0": float(B0),
        "dN": dN,
        "base_order": int(base_order),
        "use_tail_pole": bool(use_tail_pole),
        "calibrate_tail_to_c0": bool(calibrate_tail_to_c0),
        "tail_rate_factor": tail_rate_factor,
        "rates": rates,
        "decay": decay,
        "innovation_sigma": innovation_sigma,
        "L": L,
        "g": g,
        "stationary_covariance": P,
    }


def sample_stationary_mahbub_de_state(cascade, realizations, rng):
    """Draw the complete cascade state from its stationary Gaussian law."""
    P = cascade["stationary_covariance"]
    eigenvalues, eigenvectors = np.linalg.eigh(P)
    tolerance = 1e-12 * max(1.0, float(np.max(np.abs(eigenvalues))))
    if np.min(eigenvalues) < -tolerance:
        raise RuntimeError("Mahbub--De stationary covariance is not positive semidefinite")
    root = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0.0)))
    return root @ rng.standard_normal((P.shape[0], int(realizations)))


def _mahbub_de_step_and_integral(state, active, count_active, cascade, dN, rng):
    """Advance the digital cascade and trapezoid-integrate its output."""
    substate = state[:, active]
    old_output = substate[-1].copy()
    decay = cascade["decay"]
    substate[0] = (
        decay[0] * substate[0]
        + cascade["innovation_sigma"] * rng.standard_normal(size=count_active)
    )
    for j in range(1, substate.shape[0]):
        substate[j] = decay[j] * substate[j] + (1.0 - decay[j]) * substate[j - 1]
    state[:, active] = substate
    new_output = substate[-1].copy()
    integral = 0.5 * (old_output + new_output) * float(dN)
    return new_output, integral


def mahbub_de_cascade_covariance(lags, cascade):
    """Stationary covariance implied by the discrete cascade at requested lags."""
    lags = np.asarray(lags, dtype=float)
    L = cascade["L"]
    P = cascade["stationary_covariance"]
    e = np.zeros(L.shape[0], dtype=float)
    e[-1] = 1.0
    values = np.empty_like(lags)
    for i, lag in enumerate(lags):
        steps = max(0, int(round(abs(float(lag)) / cascade["dN"])))
        values[i] = e @ np.linalg.matrix_power(L, steps) @ P @ e
    return values


def _exact_ou_step_and_integral(eta0, dN, tau_c, B0, rng):
    """Return eta(N+dN) and the exact integral of eta over one step.

    The OU process is

        d eta = -eta/tau_c dN + B0/tau_c dW,

    so its stationary covariance is B0**2/(2*tau_c) exp(-|Delta N|/tau_c).
    The endpoint and time integral are sampled jointly with their exact
    Gaussian covariance.  This avoids the eta_new*dN quadrature error.
    """
    eta0 = np.asarray(eta0, dtype=float)
    q = float(dN / tau_c)
    decay = float(np.exp(-q))
    one_minus_decay = float(-np.expm1(-q))
    one_minus_decay2 = float(-np.expm1(-2.0 * q))

    var_eta_noise = (B0**2 / (2.0 * tau_c)) * one_minus_decay2
    cov_eta_integral = 0.5 * B0**2 * one_minus_decay**2

    if q < 1e-3:
        # Stable expansion of q - 2(1-exp(-q)) + (1-exp(-2q))/2.
        g = q**3 / 3.0 - q**4 / 4.0 + 7.0 * q**5 / 60.0 - q**6 / 24.0
    else:
        g = q - 2.0 * one_minus_decay + 0.5 * one_minus_decay2
    var_integral_noise = max(B0**2 * tau_c * g, 0.0)

    if var_eta_noise > 0.0:
        z_eta = rng.standard_normal(size=eta0.shape)
        z_ind = rng.standard_normal(size=eta0.shape)
        sigma_eta = np.sqrt(var_eta_noise)
        eps_eta = sigma_eta * z_eta
        projection = cov_eta_integral / sigma_eta
        conditional_var = max(
            var_integral_noise - cov_eta_integral**2 / var_eta_noise, 0.0
        )
        eps_integral = projection * z_eta + np.sqrt(conditional_var) * z_ind
    else:
        eps_eta = np.zeros_like(eta0)
        eps_integral = np.zeros_like(eta0)

    eta1 = decay * eta0 + eps_eta
    integral = tau_c * one_minus_decay * eta0 + eps_integral
    return eta1, integral


def langevin_ensemble_with_tau_c(phi0, realizations, steps, dN, beta_eff, B0,
                                 use_variable_H=True, H0=1e-5,
                                 rng_vac=None, rng_source=None, rng_init=None,
                                 keep_paths=0,
                                 potential="quadratic", stop_at_end=False,
                                 zeta_reference="classical", zeta_nonlinear=True,
                                 zeta_map="integral", zeta_mean_subtract=True,
                                 use_colored_noise=False, tau_c=0.05,
                                 source_kernel="ou", mahbub_n=None,
                                 mahbub_base_order=MAHBUB_DE_BASE_ORDER,
                                 mahbub_use_tail_pole=MAHBUB_DE_USE_TAIL_POLE,
                                 store_pdf_times_idx=None, nrem=None, phi_cl_traj=None,
                                 compute_increment_acf=True):
    if rng_vac is None:
        rng_vac = np.random.default_rng()
    if rng_source is None:
        rng_source = np.random.default_rng()
    if rng_init is None:
        rng_init = np.random.default_rng()

    source_kernel = str(source_kernel).lower().replace("-", "_")
    if source_kernel in ("mahbub", "mahbub_de", "sech2", "sech_squared"):
        source_kernel = "mahbub_de"
    if source_kernel not in ("ou", "mahbub_de"):
        raise ValueError("source_kernel must be 'ou' or 'mahbub_de'")
    if use_colored_noise and tau_c <= 0.0:
        raise ValueError("tau_c must be positive when use_colored_noise=True")
    if not COLORED_OU_MATCH_WHITE_LIMIT:
        raise ValueError("The verified model requires fixed integrated OU power.")

    phi = np.full((realizations,), phi0, dtype=float)
    eta = np.zeros(realizations, dtype=float)
    mahbub_state = None
    mahbub_cascade = None
    if use_colored_noise and source_kernel == "ou" and OU_STATIONARY_INITIALIZATION and B0 > 0.0:
        eta[:] = rng_init.normal(
            loc=0.0, scale=B0 / np.sqrt(2.0 * tau_c), size=realizations
        )
    elif use_colored_noise and source_kernel == "mahbub_de":
        if mahbub_n is None:
            mahbub_n = 2.0 / float(tau_c)
        if not np.isclose(float(tau_c), 2.0 / float(mahbub_n), rtol=1e-10, atol=1e-14):
            raise ValueError("Matched Mahbub--De comparison requires tau_c=2/n")
        mahbub_cascade = build_mahbub_de_discrete_cascade(
            n=float(mahbub_n), B0=B0, dN=dN,
            base_order=mahbub_base_order,
            use_tail_pole=mahbub_use_tail_pole,
        )
        if B0 > 0.0:
            mahbub_state = sample_stationary_mahbub_de_state(
                mahbub_cascade, realizations, rng_init
            )
        else:
            mahbub_state = np.zeros(
                (mahbub_cascade["rates"].size, realizations), dtype=float
            )
        eta[:] = mahbub_state[-1]
    alive = np.ones(realizations, dtype=bool)

    mean_traj = np.empty(steps, dtype=float)
    var_traj = np.empty(steps, dtype=float)
    skew_phi = np.empty(steps, dtype=float)
    kurt_phi = np.empty(steps, dtype=float)
    skew_zeta = np.empty(steps, dtype=float)
    kurt_zeta = np.empty(steps, dtype=float)

    keep_paths = int(keep_paths)
    sample_paths = None
    if keep_paths > 0:
        idx_paths = np.arange(min(keep_paths, realizations))
        sample_paths = np.empty((len(idx_paths), steps), dtype=float)

    phi_ref0 = float(phi0)
    increment_history = [] if compute_increment_acf else None
    acf_stride = max(1, int(round(ACF_SAMPLE_INTERVAL_N / dN)))
    acf_lag_step_N = acf_stride * dN
    acf_max_lag = max(1, int(round(ACF_MAX_LAG_N / acf_lag_step_N)))
    duration = np.full(realizations, np.nan)
    snapshots_phi = {}
    snapshots_zeta = {}
    snapshots_zeta_linear = {}
    store_pdf_times_idx = set([] if store_pdf_times_idx is None else store_pdf_times_idx)

    if nrem is None:
        nrem = build_Nrem_interpolator(phi0, beta_eff, use_variable_H, H0, potential)
    if phi_cl_traj is None:
        phi_cl_traj = integrate_classical_phi(phi0, steps, dN, beta_eff, use_variable_H, H0, potential)

    for k in range(steps):
        # Integer indices are copied before alive is updated.  This avoids a
        # shape bug when trajectories cross the end surface during this step.
        active = np.flatnonzero(alive) if stop_at_end else slice(None)
        count_active = active.size if stop_at_end else realizations
        if count_active == 0:
            mean_traj[k:] = mean_traj[k - 1]
            var_traj[k:] = var_traj[k - 1]
            skew_phi[k:] = skew_phi[k - 1]
            kurt_phi[k:] = kurt_phi[k - 1]
            skew_zeta[k:] = skew_zeta[k - 1]
            kurt_zeta[k:] = kurt_zeta[k - 1]
            if sample_paths is not None:
                sample_paths[:, k:] = sample_paths[:, [k - 1]]
            break

        A = drift_A(phi[active], beta_eff, use_variable_H, H0, potential=potential)
        B2_vac = vacuum_diffusion_sq_phi(
            phi[active], use_variable_H, H0, potential=potential
        )
        dW1 = rng_vac.standard_normal(size=count_active)

        if use_colored_noise and source_kernel == "ou":
            eta_new, exact_integral = _exact_ou_step_and_integral(
                eta[active], dN, tau_c, B0, rng_source
            )
            additive_kick = exact_integral if EXACT_INTEGRATED_OU_KICK else eta_new * dN
            eta[active] = eta_new
        elif use_colored_noise and source_kernel == "mahbub_de":
            eta_new, additive_kick = _mahbub_de_step_and_integral(
                mahbub_state, active, count_active, mahbub_cascade, dN, rng_source
            )
            eta[active] = eta_new
        else:
            dW2 = rng_source.standard_normal(size=count_active)
            additive_kick = B0 * np.sqrt(dN) * dW2

        delta_phi = A * dN + np.sqrt(np.maximum(B2_vac, 0.0) * dN) * dW1 + additive_kick
        phi[active] = phi[active] + delta_phi

        if stop_at_end:
            ended = alive & (epsilon_V(phi, potential=potential) >= 1.0)
            duration[ended & np.isnan(duration)] = (k + 1) * dN
            alive &= ~ended
            source_store = np.zeros(realizations)
            source_store[active] = additive_kick
        else:
            source_store = additive_kick

        need_diagnostics = (
            k == 0
            or k == steps - 1
            or (k + 1) % MOMENT_DIAGNOSTIC_STRIDE == 0
            or k in store_pdf_times_idx
        )
        if need_diagnostics:
            mean_traj[k] = np.mean(phi)
            var_traj[k] = np.var(phi)
            skew_phi[k] = safe_skewness(phi)
            kurt_phi[k] = safe_excess_kurtosis(phi)
            if zeta_reference == "classical":
                phi_ref = float(phi_cl_traj[k])
            elif zeta_reference == "initial":
                phi_ref = phi_ref0
            elif zeta_reference == "mean":
                phi_ref = mean_traj[k]
            else:
                raise ValueError("zeta_reference must be 'classical', 'initial', or 'mean'")

            if zeta_map == "integral":
                zeta = zeta_from_integral_deltaN(
                    phi, phi_ref, nrem, mean_subtract=zeta_mean_subtract
                )
            elif zeta_map == "taylor":
                zeta = zeta_from_deltaN(
                    phi, phi_ref, potential=potential,
                    nonlinear=zeta_nonlinear, mean_subtract=zeta_mean_subtract
                )
            else:
                raise ValueError("zeta_map must be 'integral' or 'taylor'")
            skew_zeta[k] = safe_skewness(zeta)
            kurt_zeta[k] = safe_excess_kurtosis(zeta)

            if k in store_pdf_times_idx:
                zeta_lin = zeta_linear_from_drift(
                    phi, phi_ref, beta_eff, use_variable_H, H0, potential,
                    mean_subtract=zeta_mean_subtract
                )
                snapshots_phi[k] = phi.copy()
                snapshots_zeta[k] = zeta.copy()
                snapshots_zeta_linear[k] = zeta_lin.copy()
        else:
            mean_traj[k] = mean_traj[k - 1]
            var_traj[k] = var_traj[k - 1]
            skew_phi[k] = skew_phi[k - 1]
            kurt_phi[k] = kurt_phi[k - 1]
            skew_zeta[k] = skew_zeta[k - 1]
            kurt_zeta[k] = kurt_zeta[k - 1]

        if compute_increment_acf and (k % acf_stride == 0):
            increment_history.append(
                source_store[: min(MAX_ACF_SAMPLES, realizations)].astype(np.float32).copy()
            )

        if sample_paths is not None:
            sample_paths[:, k] = phi[idx_paths]

    mean_increment_acf = None
    if compute_increment_acf and increment_history is not None and len(increment_history) > acf_max_lag + 1:
        increment_history = np.asarray(increment_history, dtype=np.float32)
        mean_increment_acf = autocorr_ensemble(increment_history, acf_max_lag)

    if stop_at_end:
        duration[np.isnan(duration)] = steps * dN

    # Return only the resolved diagnostic grid.  The evolution itself still
    # uses every dN step, but this reduces parent-process memory and checkpoint
    # size by approximately MOMENT_DIAGNOSTIC_STRIDE.
    diagnostic_step_indices = np.array(
        sorted(
            {0}
            | set(range(MOMENT_DIAGNOSTIC_STRIDE - 1, steps, MOMENT_DIAGNOSTIC_STRIDE))
            | set(store_pdf_times_idx)
            | {steps - 1}
        ),
        dtype=int,
    )
    old_to_new = {int(old): int(new) for new, old in enumerate(diagnostic_step_indices)}

    def _compress_snapshots(snapshots):
        return {old_to_new[int(k)]: value for k, value in snapshots.items()}

    mean_traj = mean_traj[diagnostic_step_indices]
    var_traj = var_traj[diagnostic_step_indices]
    skew_phi = skew_phi[diagnostic_step_indices]
    kurt_phi = kurt_phi[diagnostic_step_indices]
    skew_zeta = skew_zeta[diagnostic_step_indices]
    kurt_zeta = kurt_zeta[diagnostic_step_indices]
    snapshots_phi = _compress_snapshots(snapshots_phi)
    snapshots_zeta = _compress_snapshots(snapshots_zeta)
    snapshots_zeta_linear = _compress_snapshots(snapshots_zeta_linear)
    if sample_paths is not None:
        sample_paths = sample_paths[:, diagnostic_step_indices]

    return {
        "phi_final": phi.copy(),
        "eta_final": eta.copy(),
        "mean_phi": mean_traj,
        "var_phi": var_traj,
        "skew_phi": skew_phi,
        "kurt_phi": kurt_phi,
        "skew_zeta": skew_zeta,
        "kurt_zeta": kurt_zeta,
        "sample_paths": sample_paths,
        "diagnostic_step_indices": diagnostic_step_indices,
        "increment_acf": mean_increment_acf,
        "acf_stride": acf_stride,
        "acf_lag_step_N": acf_lag_step_N,
        "duration": duration,
        "snapshots_phi": snapshots_phi,
        "snapshots_zeta": snapshots_zeta,
        "snapshots_zeta_linear": snapshots_zeta_linear,
        "phi_cl_traj": phi_cl_traj[diagnostic_step_indices],
    }


# ============================================================
# Scenario and aggregation helpers
# ============================================================
def format_case_name(tau_c):
    return "White-noise reference" if tau_c == 0.0 else f"Colored noise, tau_c={tau_c:g}"


def run_single_case(name, seed, potential, phi0, Ntot, dN, realizations,
                    beta_eff, B0, use_variable_H, zeta_nonlinear,
                    zeta_map="integral", zeta_mean_subtract=True,
                    use_colored_noise=True, tau_c=0.5,
                    source_kernel="ou", mahbub_n=None,
                    mahbub_base_order=MAHBUB_DE_BASE_ORDER,
                    mahbub_use_tail_pole=MAHBUB_DE_USE_TAIL_POLE,
                    stop_at_end=False, zeta_reference="classical",
                    pdf_times=None, compute_increment_acf=True):
    steps = int(round(Ntot / dN))
    if not np.isclose(steps * dN, Ntot, rtol=0.0, atol=1e-12 * max(1.0, Ntot)):
        raise ValueError("Ntot must be an integer multiple of dN")
    # Separate streams keep the vacuum realization identical across tau_c while
    # preventing OU initialization from shifting the subsequent random sequence.
    child_sequences = np.random.SeedSequence(seed).spawn(3)
    rng_vac = np.random.default_rng(child_sequences[0])
    rng_source = np.random.default_rng(child_sequences[1])
    rng_init = np.random.default_rng(child_sequences[2])
    pdf_times = [] if pdf_times is None else pdf_times
    pdf_idx = {
        int(np.clip(round(float(t) / dN) - 1, 0, steps - 1))
        for t in pdf_times
    }
    nrem = build_Nrem_interpolator(phi0, beta_eff, use_variable_H, H0, potential)
    phi_cl_traj = integrate_classical_phi(phi0, steps, dN, beta_eff, use_variable_H, H0, potential)
    out = langevin_ensemble_with_tau_c(
        phi0=phi0,
        realizations=realizations,
        steps=steps,
        dN=dN,
        beta_eff=beta_eff,
        B0=B0,
        use_variable_H=use_variable_H,
        H0=H0,
        rng_vac=rng_vac,
        rng_source=rng_source,
        rng_init=rng_init,
        keep_paths=N_PLOT_PATHS,
        potential=potential,
        stop_at_end=stop_at_end,
        zeta_reference=zeta_reference,
        zeta_nonlinear=zeta_nonlinear,
        zeta_map=zeta_map,
        zeta_mean_subtract=zeta_mean_subtract,
        use_colored_noise=use_colored_noise,
        tau_c=tau_c,
        source_kernel=source_kernel,
        mahbub_n=mahbub_n,
        mahbub_base_order=mahbub_base_order,
        mahbub_use_tail_pole=mahbub_use_tail_pole,
        store_pdf_times_idx=pdf_idx,
        nrem=nrem,
        phi_cl_traj=phi_cl_traj,
        compute_increment_acf=compute_increment_acf,
    )
    out.update({
        "name": name,
        "seed": seed,
        "N": dN * (1 + out["diagnostic_step_indices"]),
        "settings": {
            "model_version": MODEL_VERSION,
            "potential": potential,
            "phi0": phi0,
            "Ntot": Ntot,
            "dN": dN,
            "steps": steps,
            "realizations": realizations,
            "beta_eff": beta_eff,
            "B0": B0,
            "use_variable_H": use_variable_H,
            "zeta_nonlinear": zeta_nonlinear,
            "zeta_map": zeta_map,
            "zeta_reference": zeta_reference,
            "zeta_mean_subtract": zeta_mean_subtract,
            "phi_end": nrem["phi_end"],
            "nrem_phi_min": nrem["phi_min"],
            "nrem_phi_max": nrem["phi_max"],
            "stop_at_end": stop_at_end,
            "use_colored_noise": use_colored_noise,
            "tau_c": tau_c,
            "source_kernel": "white" if not use_colored_noise else str(source_kernel),
            "mahbub_n": (
                float(mahbub_n) if mahbub_n is not None
                else (2.0 / float(tau_c) if use_colored_noise and str(source_kernel).lower().replace("-", "_") in ("mahbub", "mahbub_de", "sech2", "sech_squared") else None)
            ),
            "mahbub_base_order": int(mahbub_base_order),
            "mahbub_use_tail_pole": bool(mahbub_use_tail_pole),
            "mahbub_calibrate_tail_to_C0": bool(MAHBUB_DE_CALIBRATE_TAIL_TO_C0),
            "colored_ou_match_white_limit": COLORED_OU_MATCH_WHITE_LIMIT,
            "ou_stationary_initialization": OU_STATIONARY_INITIALIZATION,
            "exact_integrated_ou_kick": EXACT_INTEGRATED_OU_KICK,
            "acf_stride": out["acf_stride"],
            "acf_lag_step_N": out["acf_lag_step_N"],
            "moment_diagnostic_stride": MOMENT_DIAGNOSTIC_STRIDE,
            "pdf_times": pdf_times,
        }
    })
    return out


def _run_single_case_worker(args):
    name, case_kwargs, seed = args
    return run_single_case(name=name, seed=seed, **case_kwargs)


def aggregate_runs(name, case_kwargs, seeds):
    if PARALLEL and len(seeds) > 1:
        tasks = [(name, case_kwargs, s) for s in seeds]
        runs = []

        max_workers = min(N_WORKERS, len(tasks))
        print(f"Running {name} in parallel with {max_workers} workers...")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_seed = {
                executor.submit(_run_single_case_worker, task): task[2]
                for task in tasks
            }

            for future in as_completed(future_to_seed):
                seed = future_to_seed[future]
                try:
                    run = future.result()
                    runs.append(run)
                    print(f"  finished seed {seed}")
                except Exception as exc:
                    print(f"  seed {seed} failed: {exc}")
                    raise

        # Keep deterministic ordering by seed
        runs = sorted(runs, key=lambda r: r["seed"])

    else:
        runs = [run_single_case(name=name, seed=s, **case_kwargs) for s in seeds]

    N = runs[0]["N"]
    keys = ["mean_phi", "var_phi", "skew_phi", "kurt_phi", "skew_zeta", "kurt_zeta"]

    agg = {"name": name, "N": N, "runs": runs, "settings": runs[0]["settings"]}

    for key in keys:
        arr = np.stack([r[key] for r in runs], axis=0)
        agg[key + "_mean"] = np.mean(arr, axis=0)
        agg[key + "_std"] = np.std(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])

    agg["sample_paths"] = runs[0]["sample_paths"]

    if runs[0]["increment_acf"] is not None:
        acf_arr = np.stack([r["increment_acf"] for r in runs], axis=0)
        agg["increment_acf_mean"] = np.mean(acf_arr, axis=0)
        agg["increment_acf_std"] = np.std(acf_arr, axis=0, ddof=1) if acf_arr.shape[0] > 1 else np.zeros(acf_arr.shape[1])
    else:
        agg["increment_acf_mean"] = None
        agg["increment_acf_std"] = None

    dur_arr = np.stack([r["duration"] for r in runs], axis=0)
    agg["duration_all"] = dur_arr.reshape(-1)

    rng = np.random.default_rng(1000 + int(round(1e6 * runs[0]["settings"]["tau_c"])))
    agg["duration_kde_samples"] = prepare_duration_samples(
        agg["duration_all"],
        runs[0]["settings"]["dN"],
        rng=rng
    )

    # Aggregate snapshots across runs for PDF slices
    agg["snapshots_phi"] = {}
    agg["snapshots_zeta"] = {}
    agg["snapshots_zeta_linear"] = {}

    all_indices = sorted(set().union(*[set(r["snapshots_phi"].keys()) for r in runs]))

    for idx in all_indices:
        phi_chunks = [r["snapshots_phi"][idx] for r in runs if idx in r["snapshots_phi"]]
        zeta_chunks = [r["snapshots_zeta"][idx] for r in runs if idx in r["snapshots_zeta"]]

        agg["snapshots_phi"][idx] = np.concatenate(phi_chunks) if phi_chunks else np.array([])
        agg["snapshots_zeta"][idx] = np.concatenate(zeta_chunks) if zeta_chunks else np.array([])

        if "snapshots_zeta_linear" in runs[0]:
            zeta_lin_chunks = [
                r["snapshots_zeta_linear"][idx]
                for r in runs
                if idx in r.get("snapshots_zeta_linear", {})
            ]
            agg["snapshots_zeta_linear"][idx] = (
                np.concatenate(zeta_lin_chunks) if zeta_lin_chunks else np.array([])
            )

    return agg

def silverman_bandwidth(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return 1e-6
    std = np.std(x, ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    if not np.isfinite(sigma) or sigma <= 0.0:
        sigma = max(std, 1e-8)
    return 0.9 * sigma * n ** (-1.0 / 5.0)


def evaluate_kde_1d(samples, grid, bw_scale=DURATION_KDE_BW_SCALE):
    samples = np.asarray(samples, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if samples.size == 0:
        return np.zeros_like(grid)

    if gaussian_kde is not None and samples.size > 1:
        bw = silverman_bandwidth(samples)
        std = np.std(samples, ddof=1)
        if np.isfinite(std) and std > 0.0:
            factor = max(bw_scale * bw / std, 1e-3)
            kde = gaussian_kde(samples, bw_method=factor)
        else:
            kde = gaussian_kde(samples)
        return kde(grid)

    bw = max(bw_scale * silverman_bandwidth(samples), 1e-6)
    z = (grid[:, None] - samples[None, :]) / bw
    kernel = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    return np.mean(kernel, axis=1) / bw


def prepare_duration_samples(duration_values, dN, rng=None):
    vals = np.asarray(duration_values, dtype=float).copy()
    if DURATION_ADD_JITTER:
        if rng is None:
            rng = np.random.default_rng(123456)
        vals = vals + rng.uniform(-DURATION_JITTER_SCALE * dN,
                                 DURATION_JITTER_SCALE * dN,
                                 size=vals.shape)
    return vals


def compute_duration_diagnostics(duration_results, tail_probs=TAIL_PROBS):
    ref = duration_results[0]
    ref_vals = np.asarray(ref["duration_kde_samples"], dtype=float)
    thresholds = {p: np.quantile(ref_vals, p) for p in tail_probs}
    diagnostics = {}
    for agg in duration_results[1:]:
        vals = np.asarray(agg["duration_kde_samples"], dtype=float)
        diagnostics[agg["name"]] = {
            "tau_c": agg["settings"]["tau_c"],
            "wasserstein": wasserstein_1d_from_samples(vals, ref_vals),
            "mean_shift": np.mean(vals) - np.mean(ref_vals),
            "std_ratio": np.std(vals) / max(np.std(ref_vals), 1e-14),
        }
        for p, thr in thresholds.items():
            diagnostics[agg["name"]][f"upper_tail_excess_{int(round(100*p))}"] = np.mean(vals > thr) - np.mean(ref_vals > thr)
    return diagnostics


def summarize_terminal_values(agg):
    print("\n" + "=" * 78)
    print(agg["name"])
    print("=" * 78)
    st = agg["settings"]
    print(f"potential                : {st['potential']}")
    print(f"variable H               : {st['use_variable_H']}")
    print(f"beta_eff, B0            : {st['beta_eff']}, {st['B0']}")
    print(f"colored noise            : {st['use_colored_noise']}")
    print(f"source kernel            : {st.get('source_kernel', 'ou')}")
    print(f"tau_c                    : {st['tau_c']}")
    print(f"stop_at_end              : {st['stop_at_end']}")
    print(f"realizations             : {st['realizations']}")
    print(f"steps                    : {st['steps']}")
    print(f"seeds                    : {len(agg['runs'])}")
    print(f"final skew(phi)          : {agg['skew_phi_mean'][-1]:.6e} ± {agg['skew_phi_std'][-1]:.3e}")
    print(f"final kurt_ex(phi)       : {agg['kurt_phi_mean'][-1]:.6e} ± {agg['kurt_phi_std'][-1]:.3e}")
    print(f"final skew(zeta)         : {agg['skew_zeta_mean'][-1]:.6e} ± {agg['skew_zeta_std'][-1]:.3e}")
    print(f"final kurt_ex(zeta)      : {agg['kurt_zeta_mean'][-1]:.6e} ± {agg['kurt_zeta_std'][-1]:.3e}")
    if st['stop_at_end']:
        print(f"mean duration            : {np.mean(agg['duration_all']):.6e}")
        print(f"std duration             : {np.std(agg['duration_all']):.6e}")


# ============================================================
# Plotting
# ============================================================
def plot_moment_with_band(ax, N, mean, std, label):
    ax.plot(N, mean, lw=LINEWIDTH, label=label)
    if std is not None and np.any(std > 0.0):
        ax.fill_between(N, mean - std, mean + std, alpha=ALPHA_BAND)


def plot_random_walk_style(agg, relative=True):
    paths = agg["sample_paths"]
    y = paths - paths[:, [0]] if relative else paths
    ylabel = r"$\Delta\phi(N)$" if relative else r"$\phi(N)$"
    plt.figure(figsize=(8.8, 6.2))
    for j in range(paths.shape[0]):
        plt.plot(agg["N"], y[j], lw=0.8, alpha=0.7, drawstyle="steps-mid")
    plt.axhline(0.0 if relative else paths[0, 0], ls="--", lw=1.0)
    plt.xlabel("N (e-folds)")
    plt.ylabel(ylabel)
    plt.title(f"{agg['name']}: {paths.shape[0]} random-walk-style paths")
    plt.tight_layout()


def plot_scan_moments(scan_results, quantity="skew_phi"):
    ylabel_map = {
        "skew_phi": r"Skewness of $\phi$",
        "kurt_phi": r"Excess kurtosis of $\phi$",
        "skew_zeta": r"Skewness of $\zeta$",
        "kurt_zeta": r"Excess kurtosis of $\zeta$",
    }
    plt.figure(figsize=(9.0, 6.2))
    for agg in scan_results:
        plot_moment_with_band(plt.gca(), agg["N"], agg[quantity + "_mean"], agg[quantity + "_std"], agg["name"])
    plt.axhline(0.0, ls="--", lw=1.0)
    plt.xlabel("N (e-folds)")
    plt.ylabel(ylabel_map[quantity])
    plt.title(f"tau_c scan: {ylabel_map[quantity]}")
    plt.legend(fontsize=9, ncol=2)
    plt.tight_layout()


def plot_pdf_slices_scan(scan_results, quantity="phi", bins=PDF_BINS, times=PDF_TIMES):
    N = scan_results[0]["N"]
    fig, axes = plt.subplots(len(times), 1, figsize=(9.2, 3.3 * len(times)), sharex=False)
    if len(times) == 1:
        axes = [axes]
    snap_key = "snapshots_phi" if quantity == "phi" else "snapshots_zeta"
    xlabel = r"$\phi$" if quantity == "phi" else r"$\zeta$"
    for ax, t in zip(axes, times):
        idx = int(np.argmin(np.abs(N - t)))
        for agg in scan_results:
            vals = agg[snap_key].get(idx, np.array([]))
            if vals.size == 0:
                continue
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.6, label=agg["name"])
        ax.set_ylabel("Density")
        ax.set_title(f"{quantity} PDF at N≈{N[idx]:.2f}")
        ax.legend(fontsize=9, ncol=2)
    axes[-1].set_xlabel(xlabel)
    fig.tight_layout()


def wasserstein_1d_from_samples(a, b, grid_points=WASSERSTEIN_GRID):
    a = np.sort(np.asarray(a))
    b = np.sort(np.asarray(b))
    if a.size == 0 or b.size == 0:
        return np.nan
    u = np.linspace(0.0, 1.0, grid_points)
    qa = np.quantile(a, u)
    qb = np.quantile(b, u)
    return _trapezoid(np.abs(qa - qb), u)


def js_divergence_from_samples(a, b, bins=JS_DIAGNOSTIC_BINS,
                               q_low=JS_Q_LOW, q_high=JS_Q_HIGH,
                               eps=JS_EPS):
    """Jensen-Shannon divergence and distance between two empirical 1D PDFs.

    Returns
    -------
    djs : float
        Jensen-Shannon divergence in nats.
    djs_sqrt : float
        Jensen-Shannon distance sqrt(D_JS). This is the value most useful as
        an information-geometric distance-like diagnostic.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.nan, np.nan

    pooled = np.concatenate([a, b])
    lo, hi = np.quantile(pooled, [q_low, q_high])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(pooled))
        hi = float(np.max(pooled))
    if hi <= lo:
        return 0.0, 0.0

    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=False)
    pb, _ = np.histogram(b, bins=edges, density=False)

    pa = pa.astype(float)
    pb = pb.astype(float)

    if np.sum(pa) <= 0 or np.sum(pb) <= 0:
        return np.nan, np.nan

    pa = pa / np.sum(pa)
    pb = pb / np.sum(pb)

    # Add a small floor so the KL terms are finite and robust for empirical tails.
    pa = np.maximum(pa, eps)
    pb = np.maximum(pb, eps)
    pa = pa / np.sum(pa)
    pb = pb / np.sum(pb)

    m = 0.5 * (pa + pb)
    kl_am = np.sum(pa * np.log(pa / m))
    kl_bm = np.sum(pb * np.log(pb / m))
    djs = 0.5 * (kl_am + kl_bm)
    djs = max(float(djs), 0.0)
    return djs, np.sqrt(djs)


def compute_tail_diagnostics(scan_results, quantity="phi", times=PDF_TIMES, tail_probs=TAIL_PROBS):
    ref = scan_results[0]
    N = ref["N"]
    snap_key = "snapshots_phi" if quantity == "phi" else "snapshots_zeta"
    diagnostics = {}
    for t in times:
        idx = int(np.argmin(np.abs(N - t)))
        ref_vals = ref[snap_key].get(idx, np.array([]))
        if ref_vals.size == 0:
            continue
        diagnostics[idx] = {}
        thresholds = {p: np.quantile(ref_vals, p) for p in tail_probs}
        for agg in scan_results[1:]:
            vals = agg[snap_key].get(idx, np.array([]))
            if vals.size == 0:
                continue
            djs, djs_dist = js_divergence_from_samples(vals, ref_vals)
            entry = {
                "tau_c": agg["settings"]["tau_c"],
                "wasserstein": wasserstein_1d_from_samples(vals, ref_vals),
                "js_divergence": djs,
                "js_distance": djs_dist,
                "l1_pdf": np.nan,
            }
            xmin = min(np.min(ref_vals), np.min(vals))
            xmax = max(np.max(ref_vals), np.max(vals))
            edges = np.linspace(xmin, xmax, PDF_BINS + 1)
            h_ref, _ = np.histogram(ref_vals, bins=edges, density=True)
            h_val, _ = np.histogram(vals, bins=edges, density=True)
            dx = edges[1] - edges[0]
            entry["l1_pdf"] = np.sum(np.abs(h_val - h_ref)) * dx
            for p, thr in thresholds.items():
                entry[f"upper_tail_excess_{int(round(100*p))}"] = np.mean(vals > thr) - np.mean(ref_vals > thr)
            diagnostics[idx][agg["name"]] = entry
    return diagnostics


def print_tail_diagnostics_table(diagnostics, quantity="phi", times=None):
    if times is None:
        times = []
    print(f"\nTail diagnostics for {quantity}")
    print("-" * 72)
    for idx, entries in diagnostics.items():
        print(f"N index {idx}")
        header = ("case".ljust(32) + "tau_c".rjust(10) + "W1".rjust(14) +
                  "dJS".rjust(14) + "sqrtJS".rjust(14) + "L1(P)".rjust(14))
        for p in TAIL_PROBS:
            header += f" dTail@{int(round(100*p))}%".rjust(16)
        print(header)
        for name, entry in entries.items():
            row = name.ljust(32)
            row += (f"{entry['tau_c']:10.3g}{entry['wasserstein']:14.6e}"
                    f"{entry['js_divergence']:14.6e}{entry['js_distance']:14.6e}"
                    f"{entry['l1_pdf']:14.6e}")
            for p in TAIL_PROBS:
                row += f"{entry[f'upper_tail_excess_{int(round(100*p))}']:16.6e}"
            print(row)
        print()


def plot_pdf_difference_scan(scan_results, quantity="phi", bins=PDF_BINS, times=PDF_TIMES,
                             inset_metric="wasserstein", inset_tail_prob=0.99):
    ref = scan_results[0]
    N = ref["N"]
    snap_key = "snapshots_phi" if quantity == "phi" else "snapshots_zeta"
    xlabel = r"$\phi$" if quantity == "phi" else r"$\zeta$"

    diagnostics = compute_tail_diagnostics(scan_results, quantity=quantity, times=times, tail_probs=TAIL_PROBS)

    fig, axes = plt.subplots(
        len(times), 1, figsize=(10.5, 4.2 * len(times)), sharex=False,
        constrained_layout=True
    )
    if len(times) == 1:
        axes = [axes]

    for panel_id, (ax, t) in enumerate(zip(axes, times)):
        idx = int(np.argmin(np.abs(N - t)))
        ref_vals = ref[snap_key].get(idx, np.array([]))
        if ref_vals.size == 0:
            continue

        all_vals = [ref_vals]
        for agg in scan_results[1:]:
            vals = agg[snap_key].get(idx, np.array([]))
            if vals.size:
                all_vals.append(vals)
        all_concat = np.concatenate(all_vals)
        xmin, xmax = np.min(all_concat), np.max(all_concat)
        edges = np.linspace(xmin, xmax, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ref_hist, _ = np.histogram(ref_vals, bins=edges, density=True)

        for agg in scan_results[1:]:
            vals = agg[snap_key].get(idx, np.array([]))
            if vals.size == 0:
                continue
            hist, _ = np.histogram(vals, bins=edges, density=True)
            delta = hist - ref_hist
            ax.plot(centers, delta, lw=1.8, label=agg["name"])

        ax.axhline(0.0, ls="--", lw=1.0)
        ax.set_ylabel(r"$\Delta P$")
        ax.set_title(f"Signed PDF difference for {quantity} at N≈{N[idx]:.2f}", pad=14)

        # inset with tail-sensitive scalar diagnostics for this time slice
        inset = inset_axes(ax, width="28%", height="34%", loc="lower right", borderpad=1.2)
        tau_vals, metric_vals = [], []
        for agg in scan_results[1:]:
            name = agg["name"]
            if idx not in diagnostics or name not in diagnostics[idx]:
                continue
            tau_vals.append(diagnostics[idx][name]["tau_c"])
            if inset_metric == "wasserstein":
                metric_vals.append(diagnostics[idx][name]["wasserstein"])
                inset.set_ylabel("W1", fontsize=8)
            elif inset_metric == "js":
                metric_vals.append(diagnostics[idx][name]["js_distance"])
                inset.set_ylabel(r"$d_{JS}$", fontsize=8)
            else:
                key = f"upper_tail_excess_{int(round(100*inset_tail_prob))}"
                metric_vals.append(diagnostics[idx][name][key])
                inset.set_ylabel(r"$\Delta T$", fontsize=8)
        if tau_vals:
            inset.plot(tau_vals, metric_vals, marker="o", lw=1.2)
        inset.set_xlabel(r"$\tau_c$", fontsize=8)
        inset.tick_params(axis='both', labelsize=7)
        inset.set_title(r"$d_{\rm JS}$" if inset_metric == "js" else "metric", fontsize=8)

    axes[-1].set_xlabel(xlabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.015))
    return diagnostics



def direct_standardized_tail_table(scan_results, quantity="zeta", times=PDF_TIMES,
                                   thresholds=ZETA_TAIL_NU_THRESHOLDS):
    """Direct EPJC-friendly tail diagnostic: P(|nu|>nu_c), counts, binomial errors.

    Each case is standardized by its own mean and standard deviation at the selected
    snapshot. This isolates tail-shape changes from trivial variance changes. The
    ratio column compares each colored case with the white-noise reference.
    """
    ref = scan_results[0]
    N = ref["N"]
    if quantity == "phi":
        snap_key = "snapshots_phi"
    elif quantity == "zeta_linear":
        snap_key = "snapshots_zeta_linear"
    else:
        snap_key = "snapshots_zeta"

    rows = []
    for t in times:
        idx = int(np.argmin(np.abs(N - t)))
        ref_vals = ref[snap_key].get(idx, np.array([]))
        if ref_vals.size == 0:
            continue
        ref_nu = standardized(ref_vals)
        ref_probs = {}
        for thr in thresholds:
            ref_count = int(np.sum(np.abs(ref_nu) > thr))
            ref_p = ref_count / ref_nu.size
            ref_probs[thr] = (ref_p, ref_count)
            rows.append({
                "quantity": quantity,
                "N": float(N[idx]),
                "idx": int(idx),
                "case": ref["name"],
                "tau_c": float(ref["settings"]["tau_c"]),
                "nu_c": float(thr),
                "p_tail": ref_p,
                "count": ref_count,
                "M": int(ref_nu.size),
                "se_binom": np.sqrt(ref_p * (1.0 - ref_p) / ref_nu.size),
                "rel_se": (np.sqrt(ref_p * (1.0 - ref_p) / ref_nu.size) / ref_p) if ref_p > 0 else np.inf,
                "ratio_to_white": 1.0,
            })

        for agg in scan_results[1:]:
            vals = agg[snap_key].get(idx, np.array([]))
            if vals.size == 0:
                continue
            nu = standardized(vals)
            for thr in thresholds:
                count = int(np.sum(np.abs(nu) > thr))
                p = count / nu.size
                se = np.sqrt(p * (1.0 - p) / nu.size)
                p_ref, _ = ref_probs[thr]
                rows.append({
                    "quantity": quantity,
                    "N": float(N[idx]),
                    "idx": int(idx),
                    "case": agg["name"],
                    "tau_c": float(agg["settings"]["tau_c"]),
                    "nu_c": float(thr),
                    "p_tail": p,
                    "count": count,
                    "M": int(nu.size),
                    "se_binom": se,
                    "rel_se": (se / p) if p > 0 else np.inf,
                    "ratio_to_white": (p / p_ref) if p_ref > 0 else np.nan,
                })
    return rows




def _snapshot_key_for_quantity(quantity):
    if quantity == "phi":
        return "snapshots_phi"
    if quantity == "zeta_linear":
        return "snapshots_zeta_linear"
    return "snapshots_zeta"


def direct_white_reference_tail_table(scan_results, quantity="zeta", times=PDF_TIMES,
                                      thresholds=WHITE_REF_TAIL_NU_THRESHOLDS,
                                      include_upper=True):
    """Tail probabilities using the white-noise mean and width as fixed reference.

    This diagnostic answers: how often does a colored-noise realization enter a
    region that would be a 2, 3, or 4 sigma event in the white-noise reference?
    It complements direct_standardized_tail_table(), which standardizes each
    case by its own mean and variance and therefore mostly tests tail shape.
    """
    ref = scan_results[0]
    N = ref["N"]
    snap_key = _snapshot_key_for_quantity(quantity)
    rows = []

    for t in times:
        idx = int(np.argmin(np.abs(N - t)))
        ref_vals = ref[snap_key].get(idx, np.array([]))
        if ref_vals.size == 0:
            continue

        mu0 = float(np.mean(ref_vals))
        sigma0 = float(np.std(ref_vals, ddof=1))
        if not np.isfinite(sigma0) or sigma0 <= 0.0:
            continue

        ref_nu0 = (ref_vals - mu0) / sigma0
        ref_probs = {}

        for thr in thresholds:
            for tail_type in (["abs", "upper"] if include_upper else ["abs"]):
                if tail_type == "abs":
                    ref_mask = np.abs(ref_nu0) > thr
                else:
                    ref_mask = ref_nu0 > thr
                ref_count = int(np.sum(ref_mask))
                ref_p = ref_count / ref_nu0.size
                ref_probs[(thr, tail_type)] = ref_p
                se = np.sqrt(ref_p * (1.0 - ref_p) / ref_nu0.size)
                rows.append({
                    "quantity": quantity,
                    "N": float(N[idx]),
                    "idx": int(idx),
                    "case": ref["name"],
                    "tau_c": float(ref["settings"]["tau_c"]),
                    "nu_c_white": float(thr),
                    "tail_type": tail_type,
                    "p_tail": ref_p,
                    "count": ref_count,
                    "M": int(ref_nu0.size),
                    "se_binom": se,
                    "rel_se": (se / ref_p) if ref_p > 0 else np.inf,
                    "ratio_to_white": 1.0,
                    "white_mu": mu0,
                    "white_sigma": sigma0,
                })

        for agg in scan_results[1:]:
            vals = agg[snap_key].get(idx, np.array([]))
            if vals.size == 0:
                continue
            nu0 = (vals - mu0) / sigma0
            for thr in thresholds:
                for tail_type in (["abs", "upper"] if include_upper else ["abs"]):
                    if tail_type == "abs":
                        mask = np.abs(nu0) > thr
                    else:
                        mask = nu0 > thr
                    count = int(np.sum(mask))
                    p = count / nu0.size
                    se = np.sqrt(p * (1.0 - p) / nu0.size)
                    p_ref = ref_probs[(thr, tail_type)]
                    rows.append({
                        "quantity": quantity,
                        "N": float(N[idx]),
                        "idx": int(idx),
                        "case": agg["name"],
                        "tau_c": float(agg["settings"]["tau_c"]),
                        "nu_c_white": float(thr),
                        "tail_type": tail_type,
                        "p_tail": p,
                        "count": count,
                        "M": int(nu0.size),
                        "se_binom": se,
                        "rel_se": (se / p) if p > 0 else np.inf,
                        "ratio_to_white": (p / p_ref) if p_ref > 0 else np.nan,
                        "white_mu": mu0,
                        "white_sigma": sigma0,
                    })
    return rows


def white_reference_quantile_table(scan_results, quantity="zeta", times=PDF_TIMES,
                                   probs=REFERENCE_QUANTILE_PROBS):
    """Quantile ratios in units of the white-noise reference distribution.

    Reports both upper quantiles of nu0=(x-mu_white)/sigma_white and absolute
    quantiles of |nu0|. The latter is robust for two-sided tail comparisons.
    """
    ref = scan_results[0]
    N = ref["N"]
    snap_key = _snapshot_key_for_quantity(quantity)
    rows = []

    for t in times:
        idx = int(np.argmin(np.abs(N - t)))
        ref_vals = ref[snap_key].get(idx, np.array([]))
        if ref_vals.size == 0:
            continue
        mu0 = float(np.mean(ref_vals))
        sigma0 = float(np.std(ref_vals, ddof=1))
        if not np.isfinite(sigma0) or sigma0 <= 0.0:
            continue
        ref_nu0 = (ref_vals - mu0) / sigma0

        for mode in ["upper", "abs"]:
            ref_source = ref_nu0 if mode == "upper" else np.abs(ref_nu0)
            ref_quantiles = {p: float(np.quantile(ref_source, p)) for p in probs}
            for p in probs:
                q_ref = ref_quantiles[p]
                rows.append({
                    "quantity": quantity,
                    "N": float(N[idx]),
                    "idx": int(idx),
                    "case": ref["name"],
                    "tau_c": float(ref["settings"]["tau_c"]),
                    "mode": mode,
                    "prob": float(p),
                    "q_case": q_ref,
                    "q_white": q_ref,
                    "delta_q": 0.0,
                    "ratio_to_white": 1.0,
                    "white_mu": mu0,
                    "white_sigma": sigma0,
                })

            for agg in scan_results[1:]:
                vals = agg[snap_key].get(idx, np.array([]))
                if vals.size == 0:
                    continue
                nu0 = (vals - mu0) / sigma0
                source = nu0 if mode == "upper" else np.abs(nu0)
                for p in probs:
                    q = float(np.quantile(source, p))
                    q_ref = ref_quantiles[p]
                    rows.append({
                        "quantity": quantity,
                        "N": float(N[idx]),
                        "idx": int(idx),
                        "case": agg["name"],
                        "tau_c": float(agg["settings"]["tau_c"]),
                        "mode": mode,
                        "prob": float(p),
                        "q_case": q,
                        "q_white": q_ref,
                        "delta_q": q - q_ref,
                        "ratio_to_white": (q / q_ref) if abs(q_ref) > 1e-300 else np.nan,
                        "white_mu": mu0,
                        "white_sigma": sigma0,
                    })
    return rows


def print_white_reference_tail_table(rows, title="White-reference zeta tail diagnostics"):
    print("\n" + title)
    print("-" * 132)
    header = ("quantity".ljust(12) + "N".rjust(8) + "case".ljust(32) +
              "tau_c".rjust(9) + "nu_c0".rjust(8) + "type".rjust(8) +
              "p_tail".rjust(14) + "count/M".rjust(16) + "SE".rjust(12) +
              "relSE".rjust(12) + "ratio".rjust(12))
    print(header)
    for r in rows:
        row = (str(r["quantity"]).ljust(12) + f"{r['N']:8.2f}" + str(r["case"]).ljust(32) +
               f"{r['tau_c']:9.3g}{r['nu_c_white']:8.2f}" + str(r["tail_type"]).rjust(8) +
               f"{r['p_tail']:14.6e}" + f"{r['count']:7d}/{r['M']:<7d}" +
               f"{r['se_binom']:12.3e}{r['rel_se']:12.3e}{r['ratio_to_white']:12.3g}")
        print(row)


def save_dict_rows(rows, output_dir=DIAGNOSTIC_OUTPUT_DIR, filename="diagnostics.csv"):
    if not rows:
        return None
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


def plot_white_reference_tail_ratios(scan_results, quantity="zeta", times=PDF_TIMES,
                                     thresholds=WHITE_REF_TAIL_NU_THRESHOLDS,
                                     tail_type="abs", show_errorbars=True):
    rows = direct_white_reference_tail_table(scan_results, quantity=quantity, times=times,
                                             thresholds=thresholds, include_upper=True)
    fig, axes = plt.subplots(len(times), 1, figsize=(9.5, 3.4 * len(times)), sharex=True,
                             constrained_layout=True)
    if len(times) == 1:
        axes = [axes]

    # Reference errors for ratio propagation.
    ref_lookup = {}
    for r in rows:
        if r["tau_c"] == 0.0:
            ref_lookup[(r["idx"], r["nu_c_white"], r["tail_type"])] = r

    for ax, t in zip(axes, times):
        for thr in thresholds:
            xs, ys, yerr = [], [], []
            for r in rows:
                if (abs(r["N"] - t) < max(scan_results[0]["settings"]["dN"], 1e-9) * 2 and
                        r["nu_c_white"] == thr and r["tail_type"] == tail_type and r["tau_c"] > 0):
                    xs.append(r["tau_c"])
                    ys.append(r["ratio_to_white"])
                    ref = ref_lookup.get((r["idx"], r["nu_c_white"], r["tail_type"]))
                    if show_errorbars and ref is not None and r["p_tail"] > 0 and ref["p_tail"] > 0:
                        rel2 = (r["se_binom"] / r["p_tail"])**2 + (ref["se_binom"] / ref["p_tail"])**2
                        yerr.append(r["ratio_to_white"] * np.sqrt(rel2))
                    else:
                        yerr.append(0.0)
            if xs:
                order = np.argsort(xs)
                xs_arr = np.asarray(xs)[order]
                ys_arr = np.asarray(ys)[order]
                yerr_arr = np.asarray(yerr)[order]
                label = fr"$|\nu_0|>{thr:g}$" if tail_type == "abs" else fr"$\nu_0>{thr:g}$"
                if show_errorbars:
                    ax.errorbar(xs_arr, ys_arr, yerr=yerr_arr, marker="o", lw=1.6,
                                capsize=3, label=label)
                else:
                    ax.plot(xs_arr, ys_arr, marker="o", lw=1.6, label=label)
        ax.axhline(1.0, ls="--", lw=1.0)
        ax.set_ylabel("tail ratio")
        ax.set_title(fr"White-reference {quantity} tail ratios ({tail_type}) at $N\simeq {t:g}$", pad=10)
        ax.legend(fontsize=9, ncol=3)
    axes[-1].set_xlabel(r"$\tau_c$")
    return rows

def plot_white_reference_quantile_ratios(scan_results, quantity="zeta", times=PDF_TIMES,
                                         probs=REFERENCE_QUANTILE_PROBS,
                                         mode="abs"):
    rows = white_reference_quantile_table(scan_results, quantity=quantity, times=times, probs=probs)
    fig, axes = plt.subplots(len(times), 1, figsize=(9.0, 3.2 * len(times)), sharex=True)
    if len(times) == 1:
        axes = [axes]
    for ax, t in zip(axes, times):
        for prob in probs:
            xs, ys = [], []
            for r in rows:
                if (abs(r["N"] - t) < max(scan_results[0]["settings"]["dN"], 1e-9) * 2 and
                        r["prob"] == prob and r["mode"] == mode and r["tau_c"] > 0):
                    xs.append(r["tau_c"])
                    ys.append(r["ratio_to_white"])
            if xs:
                order = np.argsort(xs)
                ax.plot(np.asarray(xs)[order], np.asarray(ys)[order], marker="o", lw=1.6,
                        label=fr"$Q_{{{prob:g}}}$")
        ax.axhline(1.0, ls="--", lw=1.0)
        ax.set_ylabel("quantile ratio")
        ax.set_title(fr"White-reference {quantity} {mode}-quantile ratios at $N\simeq {t:g}$")
        ax.legend(fontsize=9, ncol=3)
    axes[-1].set_xlabel(r"$\tau_c$")
    fig.tight_layout()
    return rows


def plot_white_reference_survival(scan_results, quantity="zeta", times=PDF_TIMES,
                                  x_grid=SURVIVAL_X_GRID, abs_value=True):
    """Plot survival functions in units of the white-noise standard deviation."""
    ref = scan_results[0]
    N = ref["N"]
    snap_key = _snapshot_key_for_quantity(quantity)
    fig, axes = plt.subplots(len(times), 1, figsize=(9.2, 3.4 * len(times)), sharex=True)
    if len(times) == 1:
        axes = [axes]
    for ax, t in zip(axes, times):
        idx = int(np.argmin(np.abs(N - t)))
        ref_vals = ref[snap_key].get(idx, np.array([]))
        if ref_vals.size == 0:
            continue
        mu0 = float(np.mean(ref_vals))
        sigma0 = float(np.std(ref_vals, ddof=1))
        if not np.isfinite(sigma0) or sigma0 <= 0:
            continue
        for agg in scan_results:
            vals = agg[snap_key].get(idx, np.array([]))
            if vals.size == 0:
                continue
            nu0 = (vals - mu0) / sigma0
            source = np.abs(nu0) if abs_value else nu0
            surv = np.array([np.mean(source > x) for x in x_grid])
            # Avoid exactly zero on log plots.
            surv = np.maximum(surv, 0.5 / max(source.size, 1))
            ax.semilogy(x_grid, surv, lw=1.6, label=agg["name"])
        ax.set_ylabel("survival")
        label = r"$P(|\nu_0|>x)$" if abs_value else r"$P(\nu_0>x)$"
        ax.set_title(fr"White-reference survival {label} for {quantity} at $N\simeq {N[idx]:.1f}$")
        ax.legend(fontsize=8, ncol=2)
    axes[-1].set_xlabel(r"white-reference standardized threshold $x$")
    fig.tight_layout()

def print_standardized_tail_table(rows, title="Standardized zeta tail diagnostics"):
    print("\n" + title)
    print("-" * 118)
    header = ("quantity".ljust(12) + "N".rjust(8) + "case".ljust(32) +
              "tau_c".rjust(9) + "nu_c".rjust(8) + "p_tail".rjust(14) +
              "count/M".rjust(16) + "SE".rjust(12) + "relSE".rjust(12) + "ratio".rjust(12))
    print(header)
    for r in rows:
        row = (str(r["quantity"]).ljust(12) + f"{r['N']:8.2f}" + str(r["case"]).ljust(32) +
               f"{r['tau_c']:9.3g}{r['nu_c']:8.2f}{r['p_tail']:14.6e}" +
               f"{r['count']:7d}/{r['M']:<7d}{r['se_binom']:12.3e}{r['rel_se']:12.3e}{r['ratio_to_white']:12.3g}")
        print(row)


def save_standardized_tail_table(rows, output_dir=DIAGNOSTIC_OUTPUT_DIR,
                                 filename="standardized_tail_diagnostics.csv"):
    if not rows:
        return None
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


def plot_standardized_tail_ratios(scan_results, quantity="zeta", times=PDF_TIMES,
                                  thresholds=ZETA_TAIL_NU_THRESHOLDS):
    rows = direct_standardized_tail_table(scan_results, quantity=quantity, times=times, thresholds=thresholds)
    fig, axes = plt.subplots(len(times), 1, figsize=(9.0, 3.2 * len(times)), sharex=True)
    if len(times) == 1:
        axes = [axes]
    for ax, t in zip(axes, times):
        for thr in thresholds:
            xs, ys = [], []
            for r in rows:
                if abs(r["N"] - t) < max(scan_results[0]["settings"]["dN"], 1e-9) * 2 and r["nu_c"] == thr and r["tau_c"] > 0:
                    xs.append(r["tau_c"])
                    ys.append(r["ratio_to_white"])
            if xs:
                order = np.argsort(xs)
                ax.plot(np.asarray(xs)[order], np.asarray(ys)[order], marker="o", lw=1.6,
                        label=fr"$|\nu|>{thr:g}$")
        ax.axhline(1.0, ls="--", lw=1.0)
        ax.set_ylabel("tail ratio")
        ax.set_title(fr"Direct standardized {quantity} tail ratios at $N\simeq {t:g}$")
        ax.legend(fontsize=9, ncol=3)
    axes[-1].set_xlabel(r"$\tau_c$")
    fig.tight_layout()
    return rows


def save_snapshot_npz(scan_results, output_dir=DIAGNOSTIC_OUTPUT_DIR):
    """Save compact snapshot arrays so plots/tables can be regenerated without rerunning."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for agg in scan_results:
        tau = agg["settings"]["tau_c"]
        safe_tau = str(tau).replace('.', 'p')
        path = os.path.join(output_dir, f"snapshots_tau_{safe_tau}.npz")
        payload = {
            "N": agg["N"],
            "tau_c": np.array([tau]),
            "settings_json": np.array([json.dumps(agg["settings"])], dtype=object),
        }
        for idx, vals in agg["snapshots_phi"].items():
            payload[f"phi_idx_{idx}"] = vals
        for idx, vals in agg["snapshots_zeta"].items():
            payload[f"zeta_idx_{idx}"] = vals
        for idx, vals in agg.get("snapshots_zeta_linear", {}).items():
            payload[f"zeta_linear_idx_{idx}"] = vals
        np.savez_compressed(path, **payload)
        paths.append(path)
    return paths



def save_distribution_diagnostics_table(diagnostics, quantity="phi",
                                        output_dir=DIAGNOSTIC_OUTPUT_DIR):
    """Save W1, L1, JS divergence/distance and upper-tail-excess diagnostics."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{quantity}_pdf_distance_diagnostics.csv")
    rows = []
    for idx, entries in diagnostics.items():
        for name, entry in entries.items():
            row = {
                "quantity": quantity,
                "idx": int(idx),
                "case": name,
                "tau_c": float(entry["tau_c"]),
                "wasserstein": float(entry["wasserstein"]),
                "js_divergence": float(entry["js_divergence"]),
                "js_distance": float(entry["js_distance"]),
                "l1_pdf": float(entry["l1_pdf"]),
            }
            for p in TAIL_PROBS:
                key = f"upper_tail_excess_{int(round(100*p))}"
                row[key] = float(entry[key])
            rows.append(row)

    if not rows:
        return None

    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def plot_js_distance_vs_tau(scan_results, quantity="zeta", times=PDF_TIMES):
    """Plot Jensen-Shannon distance sqrt(D_JS) versus tau_c for PDF snapshots."""
    diagnostics = compute_tail_diagnostics(scan_results, quantity=quantity, times=times, tail_probs=TAIL_PROBS)
    N = scan_results[0]["N"]
    fig, ax = plt.subplots(1, 1, figsize=(8.8, 5.8))
    for t in times:
        idx = int(np.argmin(np.abs(N - t)))
        tau_vals, js_vals = [], []
        for agg in scan_results[1:]:
            name = agg["name"]
            if idx not in diagnostics or name not in diagnostics[idx]:
                continue
            tau_vals.append(diagnostics[idx][name]["tau_c"])
            js_vals.append(diagnostics[idx][name]["js_distance"])
        if tau_vals:
            order = np.argsort(tau_vals)
            ax.plot(np.asarray(tau_vals)[order], np.asarray(js_vals)[order],
                    marker="o", lw=1.7, label=f"N≈{N[idx]:.1f}")

    ax.set_xlabel(r"$\tau_c$")
    ax.set_ylabel(r"$d_{\rm JS}=\sqrt{D_{\rm JS}}$")
    ax.set_title(fr"Jensen--Shannon information distance for {quantity} PDFs")
    ax.legend()
    fig.tight_layout()
    return diagnostics


def plot_tail_diagnostics_vs_tau(scan_results, quantity="phi", times=PDF_TIMES):
    diagnostics = compute_tail_diagnostics(scan_results, quantity=quantity, times=times, tail_probs=TAIL_PROBS)
    N = scan_results[0]["N"]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 8.8), sharex=True)
    for t in times:
        idx = int(np.argmin(np.abs(N - t)))
        tau_vals, w_vals, tail_vals = [], [], []
        for agg in scan_results[1:]:
            name = agg["name"]
            if idx not in diagnostics or name not in diagnostics[idx]:
                continue
            tau_vals.append(diagnostics[idx][name]["tau_c"])
            w_vals.append(diagnostics[idx][name]["wasserstein"])
            tail_vals.append(diagnostics[idx][name][f"upper_tail_excess_{int(round(100*TAIL_PROBS[-1]))}"])
        axes[0].plot(tau_vals, w_vals, marker='o', label=f"N≈{N[idx]:.1f}")
        axes[1].plot(tau_vals, tail_vals, marker='o', label=f"N≈{N[idx]:.1f}")

    axes[0].set_ylabel("Wasserstein-1")
    axes[0].set_title(f"Tail-sensitive diagnostics vs tau_c for {quantity}")
    axes[0].legend()
    axes[1].set_xlabel(r"$\tau_c$")
    axes[1].set_ylabel(fr"$\Delta T_{{{int(round(100*TAIL_PROBS[-1]))}\%}}$")
    axes[1].legend()
    fig.tight_layout()
    return diagnostics


def plot_increment_acf_scan(scan_results):
    plt.figure(figsize=(9.0, 6.0))
    for agg in scan_results:
        if agg["increment_acf_mean"] is None:
            continue
        lags = (
            np.arange(len(agg["increment_acf_mean"]))
            * agg["settings"]["acf_lag_step_N"]
        )
        plot_moment_with_band(plt.gca(), lags, agg["increment_acf_mean"], agg["increment_acf_std"], agg["name"])
    plt.axhline(0.0, ls="--", lw=1.0)
    plt.xlabel(r"Lag in $N$")
    plt.ylabel("Autocorrelation of sourced-noise increment")
    plt.title("tau_c scan: sourced-noise memory diagnostic")
    plt.legend(fontsize=9, ncol=2)
    plt.tight_layout()


def plot_duration_hist_scan(duration_results):
    plt.figure(figsize=(9.0, 6.0))
    for agg in duration_results:
        vals = agg["duration_kde_samples"]
        grid = np.linspace(np.min(vals), np.max(vals), DURATION_KDE_POINTS)
        dens = evaluate_kde_1d(vals, grid)
        plt.plot(grid, dens, lw=1.8, label=agg["name"])
    plt.xlabel("Inflation duration / first-passage time")
    plt.ylabel("Density")
    plt.title("tau_c scan: inflation duration distributions (KDE)")
    plt.legend(fontsize=9, ncol=2)
    plt.tight_layout()


def plot_duration_publication_figure(duration_results, tail_probs=TAIL_PROBS, save_path=None):
    diagnostics = compute_duration_diagnostics(duration_results, tail_probs=tail_probs)
    ref = duration_results[0]
    ref_vals = ref["duration_kde_samples"]
    all_vals = [agg["duration_kde_samples"] for agg in duration_results]
    xmin = min(np.min(v) for v in all_vals)
    xmax = max(np.max(v) for v in all_vals)
    pad = 0.05 * max(xmax - xmin, 1e-10)
    grid = np.linspace(xmin - pad, xmax + pad, DURATION_KDE_POINTS)
    ref_pdf = evaluate_kde_1d(ref_vals, grid)

    taus = []
    w1_vals = []
    tail_vals = []

    fig, axes = plt.subplots(3, 1, figsize=(9.2, 10.8), sharex=False,
                             gridspec_kw={"height_ratios": [1.2, 1.0, 0.9]})

    # top: resolved duration PDFs
    for agg in duration_results:
        vals = agg["duration_kde_samples"]
        pdf = evaluate_kde_1d(vals, grid)
        axes[0].plot(grid, pdf, lw=1.9, label=agg["name"])
    axes[0].set_ylabel("Density")
    axes[0].set_title("Inflation-duration distributions from resolved KDEs")
    axes[0].legend(fontsize=9, ncol=2)

    # middle: signed difference relative to white-noise reference
    for agg in duration_results[1:]:
        vals = agg["duration_kde_samples"]
        pdf = evaluate_kde_1d(vals, grid)
        axes[1].plot(grid, pdf - ref_pdf, lw=1.8, label=agg["name"])
    axes[1].axhline(0.0, ls="--", lw=1.0)
    axes[1].set_ylabel(r"$\Delta P$")
    axes[1].set_title("Signed duration-PDF difference relative to white noise")
    axes[1].legend(fontsize=9, ncol=2)

    # bottom: tail-sensitive metrics vs tau_c
    for name, entry in diagnostics.items():
        taus.append(entry["tau_c"])
        w1_vals.append(entry["wasserstein"])
        tail_vals.append(entry[f"upper_tail_excess_{int(round(100*tail_probs[-1]))}"])
    order = np.argsort(taus)
    taus = np.asarray(taus)[order]
    w1_vals = np.asarray(w1_vals)[order]
    tail_vals = np.asarray(tail_vals)[order]
    axb = axes[2]
    axb.plot(taus, w1_vals, marker="o", lw=1.6)
    axb.set_xlabel(r"$\tau_c$")
    axb.set_ylabel("Wasserstein-1")
    axb.set_title("Tail-sensitive duration diagnostics vs correlation time")
    axb_twin = axb.twinx()
    axb_twin.plot(taus, tail_vals, marker="s", lw=1.4, ls="--")
    axb_twin.set_ylabel(fr"$\Delta T_{{{int(round(100*tail_probs[-1]))}\%}}$")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return diagnostics, fig


def print_duration_diagnostics_table(diagnostics):
    print("\nDuration diagnostics relative to white-noise reference")
    print("-" * 86)
    header = "case".ljust(32) + "tau_c".rjust(10) + "W1".rjust(14) + "dMean".rjust(14) + "std/std_ref".rjust(14)
    for p in TAIL_PROBS:
        header += f" dTail@{int(round(100*p))}%".rjust(16)
    print(header)
    for name, entry in diagnostics.items():
        row = name.ljust(32)
        row += f"{entry['tau_c']:10.3g}{entry['wasserstein']:14.6e}{entry['mean_shift']:14.6e}{entry['std_ratio']:14.6e}"
        for p in TAIL_PROBS:
            row += f"{entry[f'upper_tail_excess_{int(round(100*p))}']:16.6e}"
        print(row)


def plot_terminal_summary_vs_tau(scan_results):
    taus = np.array([agg["settings"]["tau_c"] for agg in scan_results], dtype=float)
    skew_phi = np.array([agg["skew_phi_mean"][-1] for agg in scan_results])
    kurt_phi = np.array([agg["kurt_phi_mean"][-1] for agg in scan_results])
    skew_zeta = np.array([agg["skew_zeta_mean"][-1] for agg in scan_results])
    kurt_zeta = np.array([agg["kurt_zeta_mean"][-1] for agg in scan_results])

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 9.2), sharex=True)
    axes[0].plot(taus, skew_phi, marker='o', label=r'final skew$(\phi)$')
    axes[0].plot(taus, skew_zeta, marker='s', label=r'final skew$(\zeta)$')
    axes[0].axhline(0.0, ls='--', lw=1.0)
    axes[0].set_ylabel('Skewness')
    axes[0].set_title('Terminal higher moments vs tau_c')
    axes[0].legend()

    axes[1].plot(taus, kurt_phi, marker='o', label=r'final kurt$_{\rm ex}(\phi)$')
    axes[1].plot(taus, kurt_zeta, marker='s', label=r'final kurt$_{\rm ex}(\zeta)$')
    axes[1].axhline(0.0, ls='--', lw=1.0)
    axes[1].set_xlabel(r'$\tau_c$')
    axes[1].set_ylabel('Excess kurtosis')
    axes[1].legend()
    fig.tight_layout()


# ============================================================
# Main driver
# ============================================================
def make_case_kwargs(tau_c, stop_at_end=False):
    compute_increment_acf = COMPUTE_INCREMENT_ACF and (not stop_at_end or COMPUTE_INCREMENT_ACF_DURATION_RUNS)
    return dict(
        potential=POTENTIAL,
        phi0=PHI0,
        Ntot=DEFAULT_NTOT,
        dN=DEFAULT_DN,
        realizations=DEFAULT_REALIZATIONS,
        beta_eff=BETA_EFF,
        B0=B0,
        use_variable_H=USE_VARIABLE_H,
        zeta_nonlinear=ZETA_NONLINEAR,
        zeta_map=ZETA_MAP,
        zeta_mean_subtract=ZETA_MEAN_SUBTRACT,
        use_colored_noise=(tau_c > 0.0),
        tau_c=tau_c,
        stop_at_end=stop_at_end,
        zeta_reference=ZETA_REFERENCE,
        pdf_times=PDF_TIMES,
        compute_increment_acf=compute_increment_acf,
    )




def beta_closure_ratios(beta_eff, phi_ref=PHI0, potential=POTENTIAL,
                        use_variable_H=USE_VARIABLE_H, H0=H0):
    """Return |A_gauge|/|A_slowroll| for the drift-only closure."""
    phi = float(phi_ref)
    H = float(H_of_phi(phi, potential=potential)) if use_variable_H else float(H0)
    H2 = max(H * H, 1e-60)
    A_sr = -float(Vp(phi, potential=potential)) / (3.0 * H2)
    A_g = float(gauge_backreaction_force(H, beta_eff)) / (3.0 * H2)
    drift_ratio = abs(A_g) / max(abs(A_sr), 1e-300)

    return {
        "phi_ref": phi,
        "A_sr": A_sr,
        "A_gauge": A_g,
        "drift_ratio": drift_ratio,
        "B2_vac": H2 / (4.0 * np.pi**2),
    }


def model_scale_audit(phi_ref=PHI0, beta_eff=BETA_EFF, B0_value=B0,
                      potential=POTENTIAL, use_variable_H=USE_VARIABLE_H):
    """Report the actual relative sizes of drift and noise terms."""
    H = float(H_of_phi(phi_ref, potential)) if use_variable_H else float(H0)
    ratios = beta_closure_ratios(
        beta_eff, phi_ref=phi_ref, potential=potential,
        use_variable_H=use_variable_H, H0=H0
    )
    Bvac = float(np.sqrt(vacuum_diffusion_sq_N(H)))
    return {
        "phi_ref": float(phi_ref),
        "H": H,
        "A_slowroll": ratios["A_sr"],
        "A_gauge_eff": ratios["A_gauge"],
        "drift_ratio": ratios["drift_ratio"],
        "B_vac": Bvac,
        "B0": float(B0_value),
        "B0_over_B_vac": float(B0_value) / max(Bvac, 1e-300),
    }


def print_model_scale_audit():
    audit = model_scale_audit()
    print("Model scale audit at phi0")
    print(f"H(phi0)            : {audit['H']:.6e}")
    print(f"A_slowroll         : {audit['A_slowroll']:.6e}")
    print(f"A_gauge_eff        : {audit['A_gauge_eff']:.6e}")
    print(f"|A_g|/|A_sr|       : {audit['drift_ratio']:.6e}")
    print(f"B_vac              : {audit['B_vac']:.6e}")
    print(f"B0/B_vac           : {audit['B0_over_B_vac']:.6e}")


def make_beta_test_case_kwargs(case, tau_c, stop_at_end=False):
    """Build kwargs for a beta_eff drift-closure sensitivity run."""
    kw = make_case_kwargs(tau_c, stop_at_end=stop_at_end)
    kw["beta_eff"] = float(case["beta_eff"])
    kw["realizations"] = int(BETA_TEST_REALIZATIONS)
    # The beta test is mainly a snapshot/PDF diagnostic; ACF is not needed for every case.
    kw["compute_increment_acf"] = False
    return kw


def _case_short_label(name):
    return str(name).split(", tau_c=")[0]


def beta_test_summary_rows(beta_results, tau_c, quantity="zeta", times=PDF_TIMES,
                           tail_thresholds=(2.0, 3.0)):
    """Summarize beta_eff drift-closure test relative to the first case, usually beta0."""
    diag = compute_tail_diagnostics(beta_results, quantity=quantity, times=times, tail_probs=TAIL_PROBS)
    tail_rows = direct_white_reference_tail_table(beta_results, quantity=quantity, times=times,
                                                  thresholds=tail_thresholds, include_upper=False)
    tail_lookup = {}
    for r in tail_rows:
        if r["tail_type"] == "abs":
            tail_lookup[(r["idx"], r["case"], r["nu_c_white"])] = r

    rows = []
    for idx, entries in diag.items():
        Nval = float(beta_results[0]["N"][idx])
        for agg in beta_results:
            name = agg["name"]
            st = agg["settings"]
            ratios = beta_closure_ratios(st.get("beta_eff", 0.0),
                                          phi_ref=st.get("phi0", PHI0),
                                          potential=st.get("potential", POTENTIAL),
                                          use_variable_H=st.get("use_variable_H", USE_VARIABLE_H),
                                          H0=H0)
            base = {
                "case": _case_short_label(name),
                "tau_c": float(tau_c),
                "N": Nval,
                "idx": int(idx),
                "beta_eff": float(st.get("beta_eff", 0.0)),
                "drift_ratio_phi0": ratios["drift_ratio"],
            }
            if name == beta_results[0]["name"]:
                base.update({"wasserstein": 0.0, "js_divergence": 0.0, "js_distance": 0.0,
                             "l1_pdf": 0.0})
            else:
                e = entries.get(name, {})
                base.update({
                    "wasserstein": float(e.get("wasserstein", np.nan)),
                    "js_divergence": float(e.get("js_divergence", np.nan)),
                    "js_distance": float(e.get("js_distance", np.nan)),
                    "l1_pdf": float(e.get("l1_pdf", np.nan)),
                })
            for thr in tail_thresholds:
                tr = tail_lookup.get((idx, name, float(thr)))
                if tr is not None:
                    base[f"p_abs_white_ref_gt_{thr:g}"] = float(tr["p_tail"])
                    base[f"ratio_abs_white_ref_gt_{thr:g}"] = float(tr["ratio_to_white"])
                    base[f"count_abs_white_ref_gt_{thr:g}"] = int(tr["count"])
                    base[f"se_abs_white_ref_gt_{thr:g}"] = float(tr["se_binom"])
            rows.append(base)
    return rows


def plot_beta_closure_summary(beta_results, tau_c, quantity="zeta", time=PDF_TIMES[-1],
                              tail_threshold=3.0):
    """Compact figure: beta closure sensitivity in PDF distance and white-reference tail occupation."""
    N = beta_results[0]["N"]
    idx = int(np.argmin(np.abs(N - time)))
    diag = compute_tail_diagnostics(beta_results, quantity=quantity, times=[time], tail_probs=TAIL_PROBS)
    tail_rows = direct_white_reference_tail_table(beta_results, quantity=quantity, times=[time],
                                                  thresholds=[tail_threshold], include_upper=False)

    labels = [_case_short_label(agg["name"]) for agg in beta_results]
    x = np.arange(len(labels))
    w1 = np.zeros(len(labels))
    djs = np.zeros(len(labels))
    tail_ratio = np.ones(len(labels))
    tail_err = np.zeros(len(labels))

    ref_tail = None
    for r in tail_rows:
        if r["case"] == beta_results[0]["name"] and r["tail_type"] == "abs":
            ref_tail = r
            break

    for j, agg in enumerate(beta_results):
        if j > 0:
            e = diag.get(idx, {}).get(agg["name"], {})
            w1[j] = e.get("wasserstein", np.nan)
            djs[j] = e.get("js_distance", np.nan)
        for r in tail_rows:
            if r["case"] == agg["name"] and r["tail_type"] == "abs":
                tail_ratio[j] = r["ratio_to_white"]
                if ref_tail is not None and r["p_tail"] > 0 and ref_tail["p_tail"] > 0:
                    rel2 = (r["se_binom"] / r["p_tail"])**2 + (ref_tail["se_binom"] / ref_tail["p_tail"])**2
                    tail_err[j] = r["ratio_to_white"] * np.sqrt(rel2)
                break

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 9.0), sharex=True, constrained_layout=True)
    axes[0].bar(x, w1)
    axes[0].set_ylabel(r"$W_1$")
    axes[0].set_title(fr"beta_eff drift-closure sensitivity at $\tau_c={tau_c:g}$, $N\simeq {N[idx]:.1f}$")
    axes[1].bar(x, djs)
    axes[1].set_ylabel(r"$d_{\rm JS}$")
    axes[2].errorbar(x, tail_ratio, yerr=tail_err, marker="o", ls="none", capsize=3)
    axes[2].axhline(1.0, ls="--", lw=1.0)
    axes[2].set_ylabel(fr"$P(|\nu_0|>{tail_threshold:g})$ ratio")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=25, ha="right")
    axes[2].set_xlabel("beta_eff drift-closure case")
    return fig


def run_beta_closure_tests():
    """Run optional beta_eff drift-closure sensitivity tests."""
    all_rows = []
    os.makedirs(DIAGNOSTIC_OUTPUT_DIR, exist_ok=True)
    print("\n" + "=" * 78)
    print("Running beta_eff drift-closure sensitivity tests")
    print("=" * 78)
    for case in BETA_TEST_CASES:
        ratios = beta_closure_ratios(case["beta_eff"])
        print(
            f"{case['label']}: beta_eff={case['beta_eff']}, "
            f"drift_ratio(phi0)={ratios['drift_ratio']:.3e}"
        )

    for tau_c in BETA_TEST_TAU_C_VALUES:
        beta_results = []
        for case in BETA_TEST_CASES:
            name = f"{case['label']}, tau_c={tau_c:g}"
            agg = aggregate_runs(
                name=name,
                case_kwargs=make_beta_test_case_kwargs(case, tau_c, stop_at_end=False),
                seeds=BETA_TEST_SEEDS,
            )
            summarize_terminal_values(agg)
            beta_results.append(agg)
        rows = beta_test_summary_rows(beta_results, tau_c=tau_c, quantity="zeta")
        all_rows.extend(rows)
        plot_beta_closure_summary(beta_results, tau_c=tau_c, quantity="zeta", time=PDF_TIMES[-1])
        save_snapshot_npz(beta_results, output_dir=os.path.join(DIAGNOSTIC_OUTPUT_DIR, f"beta_test_tau_{str(tau_c).replace('.', 'p')}"))

    path = save_dict_rows(all_rows, filename="beta_closure_sensitivity_diagnostics.csv")
    print(f"Saved beta_eff drift-closure sensitivity diagnostics to: {path}")
    return all_rows


# ============================================================
# Campaign-suite runner
# ============================================================
def aggregate_completed_runs(name, runs):
    """Aggregate a precomputed list of run_single_case outputs.

    This is the same aggregation logic as aggregate_runs(), but it allows the
    campaign runner to parallelize over all (case, tau_c, seed) jobs at once.
    """
    runs = sorted(runs, key=lambda r: r["seed"])
    N = runs[0]["N"]
    keys = ["mean_phi", "var_phi", "skew_phi", "kurt_phi", "skew_zeta", "kurt_zeta"]

    agg = {"name": name, "N": N, "runs": runs, "settings": runs[0]["settings"]}

    for key in keys:
        arr = np.stack([r[key] for r in runs], axis=0)
        agg[key + "_mean"] = np.mean(arr, axis=0)
        agg[key + "_std"] = np.std(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])

    agg["sample_paths"] = runs[0]["sample_paths"]

    if runs[0]["increment_acf"] is not None:
        acf_arr = np.stack([r["increment_acf"] for r in runs], axis=0)
        agg["increment_acf_mean"] = np.mean(acf_arr, axis=0)
        agg["increment_acf_std"] = np.std(acf_arr, axis=0, ddof=1) if acf_arr.shape[0] > 1 else np.zeros(acf_arr.shape[1])
    else:
        agg["increment_acf_mean"] = None
        agg["increment_acf_std"] = None

    dur_arr = np.stack([r["duration"] for r in runs], axis=0)
    agg["duration_all"] = dur_arr.reshape(-1)

    rng = np.random.default_rng(1000 + int(round(1e6 * runs[0]["settings"]["tau_c"])))
    agg["duration_kde_samples"] = prepare_duration_samples(
        agg["duration_all"],
        runs[0]["settings"]["dN"],
        rng=rng,
    )

    agg["snapshots_phi"] = {}
    agg["snapshots_zeta"] = {}
    agg["snapshots_zeta_linear"] = {}

    all_indices = sorted(set().union(*[set(r["snapshots_phi"].keys()) for r in runs]))
    for idx in all_indices:
        phi_chunks = [r["snapshots_phi"][idx] for r in runs if idx in r["snapshots_phi"]]
        zeta_chunks = [r["snapshots_zeta"][idx] for r in runs if idx in r["snapshots_zeta"]]
        agg["snapshots_phi"][idx] = np.concatenate(phi_chunks) if phi_chunks else np.array([])
        agg["snapshots_zeta"][idx] = np.concatenate(zeta_chunks) if zeta_chunks else np.array([])
        if "snapshots_zeta_linear" in runs[0]:
            zeta_lin_chunks = [
                r["snapshots_zeta_linear"][idx]
                for r in runs
                if idx in r.get("snapshots_zeta_linear", {})
            ]
            agg["snapshots_zeta_linear"][idx] = np.concatenate(zeta_lin_chunks) if zeta_lin_chunks else np.array([])

    return agg


def make_campaign_case_kwargs(campaign, case, tau_c, stop_at_end=False,
                              dN_override=None, B0_override=None):
    """Build kwargs for one campaign case/tau value.

    dN_override is used by numerical-convergence campaigns. B0_override is used
    by corrected B0-sensitivity campaigns. Normal tau scans use the campaign's
    own B0 and the global DEFAULT_DN.
    """
    compute_increment_acf = COMPUTE_INCREMENT_ACF and (not stop_at_end or COMPUTE_INCREMENT_ACF_DURATION_RUNS)
    # Disable ACF for beta and convergence campaigns by default to avoid unnecessary memory/time.
    if campaign.get("kind") in ("beta_scan", "dn_scan", "b0_scan"):
        compute_increment_acf = False
    dN_val = float(DEFAULT_DN if dN_override is None else dN_override)
    B0_val = float(campaign.get("B0", B0) if B0_override is None else B0_override)
    return dict(
        potential=POTENTIAL,
        phi0=PHI0,
        Ntot=float(campaign.get("Ntot", DEFAULT_NTOT)),
        dN=dN_val,
        realizations=int(campaign.get("realizations", DEFAULT_REALIZATIONS)),
        beta_eff=float(case["beta_eff"]),
        B0=B0_val,
        use_variable_H=USE_VARIABLE_H,
        zeta_nonlinear=ZETA_NONLINEAR,
        zeta_map=ZETA_MAP,
        zeta_mean_subtract=ZETA_MEAN_SUBTRACT,
        use_colored_noise=(tau_c > 0.0),
        tau_c=float(tau_c),
        source_kernel="ou",
        stop_at_end=stop_at_end,
        zeta_reference=ZETA_REFERENCE,
        pdf_times=PDF_TIMES,
        compute_increment_acf=compute_increment_acf,
    )


def campaign_case_name(campaign, case, tau_c, dN=None, B0_value=None):
    kind = campaign.get("kind")
    if kind == "dn_scan":
        return f"dN={float(dN):.1e}, tau_c={float(tau_c):g}"
    if kind == "b0_scan":
        return f"B0={float(B0_value):.3g}, tau_c={float(tau_c):g}"
    if kind == "tau_scan" and len(campaign.get("cases", [])) == 1:
        return format_case_name(tau_c)
    return f"{case['label']}, tau_c={tau_c:g}"


def _campaign_task_iterator(campaign):
    """Yield (name, kwargs, seed, meta) for all jobs in a campaign."""
    seeds = list(campaign.get("seeds", SEEDS))
    cases = list(campaign.get("cases", []))
    taus = list(campaign.get("tau_c_values", TAU_C_VALUES))
    kind = campaign.get("kind")

    if kind == "dn_scan":
        for dN_val in campaign.get("dN_values", [DEFAULT_DN]):
            for tau_c in taus:
                for case in cases:
                    name = campaign_case_name(campaign, case, tau_c, dN=dN_val)
                    kwargs = make_campaign_case_kwargs(campaign, case, tau_c, stop_at_end=False,
                                                       dN_override=dN_val)
                    for seed in seeds:
                        meta = {"name": name, "case_label": case["label"], "tau_c": float(tau_c),
                                "dN": float(dN_val), "B0": float(kwargs["B0"]), "seed": seed}
                        yield (name, kwargs, seed), meta
    elif kind == "b0_scan":
        for b0_val in campaign.get("B0_values", [campaign.get("B0", B0)]):
            for tau_c in taus:
                for case in cases:
                    name = campaign_case_name(campaign, case, tau_c, B0_value=b0_val)
                    kwargs = make_campaign_case_kwargs(campaign, case, tau_c, stop_at_end=False,
                                                       B0_override=b0_val)
                    for seed in seeds:
                        meta = {"name": name, "case_label": case["label"], "tau_c": float(tau_c),
                                "dN": float(kwargs["dN"]), "B0": float(b0_val), "seed": seed}
                        yield (name, kwargs, seed), meta
    else:
        for tau_c in taus:
            for case in cases:
                name = campaign_case_name(campaign, case, tau_c)
                kwargs = make_campaign_case_kwargs(campaign, case, tau_c, stop_at_end=False)
                for seed in seeds:
                    meta = {"name": name, "case_label": case["label"], "tau_c": float(tau_c),
                            "dN": float(kwargs["dN"]), "B0": float(kwargs["B0"]), "seed": seed}
                    yield (name, kwargs, seed), meta


def run_campaign_parallel(campaign):
    """Run all jobs in a campaign using one flat process pool."""
    label = campaign["label"]
    tasks, meta = [], []
    for task, m in _campaign_task_iterator(campaign):
        tasks.append(task)
        meta.append(m)

    print("\n" + "=" * 78)
    print(f"Campaign: {label}")
    print(campaign.get("description", ""))
    print(f"kind={campaign.get('kind')}, total jobs={len(tasks)}, seeds={len(campaign.get('seeds', SEEDS))}")
    if campaign.get("kind") == "dn_scan":
        print(f"dN values={campaign.get('dN_values')}, tau_c values={campaign.get('tau_c_values')}")
    elif campaign.get("kind") == "b0_scan":
        print(f"B0 values={campaign.get('B0_values')}, tau_c values={campaign.get('tau_c_values')}")
    else:
        print(f"tau_c values={campaign.get('tau_c_values', TAU_C_VALUES)}")
    print(f"Running campaign with {min(CAMPAIGN_N_WORKERS, len(tasks))} workers...")
    print("=" * 78)

    runs_by_name = {m["name"]: [] for m in meta}
    max_workers = min(CAMPAIGN_N_WORKERS, len(tasks))
    if PARALLEL and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_meta = {executor.submit(_run_single_case_worker, task): m for task, m in zip(tasks, meta)}
            for future in as_completed(future_to_meta):
                m = future_to_meta[future]
                try:
                    run = future.result()
                    runs_by_name[m["name"]].append(run)
                    print(f"  finished {m['name']} seed {m['seed']}")
                except Exception as exc:
                    print(f"  failed {m['name']} seed {m['seed']}: {exc}")
                    raise
    else:
        for task, m in zip(tasks, meta):
            run = _run_single_case_worker(task)
            runs_by_name[m["name"]].append(run)
            print(f"  finished {m['name']} seed {m['seed']}")

    # Deterministic output order follows the task iterator's first occurrence of each name.
    ordered_names = []
    for m in meta:
        if m["name"] not in ordered_names:
            ordered_names.append(m["name"])
    aggs = []
    for name in ordered_names:
        agg = aggregate_completed_runs(name, runs_by_name[name])
        summarize_terminal_values(agg)
        aggs.append(agg)
    return aggs


def save_all_open_figures(output_dir, prefix="figure", close=True):
    """Save all currently open matplotlib figures to output_dir."""
    if not CAMPAIGN_SAVE_FIGURES:
        return []
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for j, num in enumerate(plt.get_fignums(), start=1):
        fig = plt.figure(num)
        path = os.path.join(output_dir, f"{prefix}_{j:02d}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    if close:
        plt.close("all")
    return paths


def save_campaign_checkpoint(campaign_label, results, output_dir):
    import pickle
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{campaign_label}_checkpoint.pkl")
    with open(path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved campaign checkpoint: {path}")
    return path




def snapshot_extended_summary_table(scan_results, quantities=("phi", "zeta", "zeta_linear"),
                                    times=PDF_TIMES,
                                    probs=(0.001, 0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.995, 0.999),
                                    sigma_thresholds=(2.0, 3.0, 4.0)):
    """Extended distribution statistics for paper tables and post-processing.

    For each snapshot, this reports moments, quantiles, absolute quantiles,
    per-case standardized tail probabilities, and white-reference tail
    probabilities.  The latter uses the tau_c=0 case at the same N and quantity
    as the fixed reference distribution.
    """
    if not scan_results:
        return []
    ref = scan_results[0]
    N = ref["N"]
    rows = []
    for quantity in quantities:
        snap_key = _snapshot_key_for_quantity(quantity)
        for t in times:
            idx = int(np.argmin(np.abs(N - t)))
            ref_vals = ref.get(snap_key, {}).get(idx, np.array([]))
            if ref_vals.size == 0:
                continue
            mu0 = float(np.mean(ref_vals))
            sig0 = float(np.std(ref_vals, ddof=1))
            for agg in scan_results:
                vals = agg.get(snap_key, {}).get(idx, np.array([]))
                if vals.size == 0:
                    continue
                vals = np.asarray(vals, dtype=float)
                mu = float(np.mean(vals))
                sig = float(np.std(vals, ddof=1))
                row = {
                    "quantity": quantity,
                    "N": float(N[idx]),
                    "idx": int(idx),
                    "case": agg["name"],
                    "tau_c": float(agg["settings"]["tau_c"]),
                    "B0": float(agg["settings"].get("B0", np.nan)),
                    "M": int(vals.size),
                    "mean": mu,
                    "variance": float(np.var(vals, ddof=1)),
                    "std": sig,
                    "skew": float(safe_skewness(vals)),
                    "excess_kurtosis": float(safe_excess_kurtosis(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "white_reference_mean": mu0,
                    "white_reference_std": sig0,
                    "std_ratio_to_white": (sig / sig0) if sig0 > 0 else np.nan,
                    "mean_shift_in_white_sigma": ((mu - mu0) / sig0) if sig0 > 0 else np.nan,
                }
                for p in probs:
                    q = float(np.quantile(vals, p))
                    row["q_%g" % p] = q
                    row["abs_q_%g" % p] = float(np.quantile(np.abs(vals - mu), p))
                    if sig0 > 0:
                        nu0 = (vals - mu0) / sig0
                        row["white_ref_nu_q_%g" % p] = float(np.quantile(nu0, p))
                        row["white_ref_abs_nu_q_%g" % p] = float(np.quantile(np.abs(nu0), p))
                if sig > 0:
                    nu = (vals - mu) / sig
                else:
                    nu = np.zeros_like(vals)
                if sig0 > 0:
                    nu0 = (vals - mu0) / sig0
                else:
                    nu0 = np.zeros_like(vals)
                for thr in sigma_thresholds:
                    p_self_abs = float(np.mean(np.abs(nu) > thr))
                    p_white_abs = float(np.mean(np.abs(nu0) > thr))
                    p_white_upper = float(np.mean(nu0 > thr))
                    row["p_self_abs_nu_gt_%g" % thr] = p_self_abs
                    row["count_self_abs_nu_gt_%g" % thr] = int(np.sum(np.abs(nu) > thr))
                    row["p_white_ref_abs_nu_gt_%g" % thr] = p_white_abs
                    row["count_white_ref_abs_nu_gt_%g" % thr] = int(np.sum(np.abs(nu0) > thr))
                    row["p_white_ref_upper_nu_gt_%g" % thr] = p_white_upper
                    row["count_white_ref_upper_nu_gt_%g" % thr] = int(np.sum(nu0 > thr))
                rows.append(row)
    return rows


def _select_scan_results_by_tau(scan_results, selected_tau_c):
    """Return white reference plus selected tau_c values, preserving requested order."""
    selected = []
    # Always include tau_c=0 first when available.
    for agg in scan_results:
        if abs(float(agg["settings"].get("tau_c", np.nan))) < 1e-14:
            selected.append(agg)
            break
    for tau in selected_tau_c:
        if abs(float(tau)) < 1e-14:
            continue
        matches = [agg for agg in scan_results if abs(float(agg["settings"].get("tau_c", np.nan)) - float(tau)) < 1e-12]
        if matches:
            selected.append(matches[0])
    return selected


def plot_pdf_difference_scan_selected(scan_results, quantity="zeta", bins=PDF_BINS,
                                      times=SELECTED_PDF_DIFFERENCE_TIMES,
                                      selected_tau_c=SELECTED_PDF_DIFFERENCE_TAU_C_VALUES,
                                      inset_metric="js"):
    """Less crowded signed PDF-difference plot for paper figures.

    This reuses plot_pdf_difference_scan but only includes selected colored-noise
    curves, by default tau_c=0.05,0.2,1.0, plus the white-noise reference.
    """
    selected = _select_scan_results_by_tau(scan_results, selected_tau_c)
    if len(selected) < 2:
        print("Not enough selected tau_c cases to make reduced PDF-difference plot.")
        return {}
    return plot_pdf_difference_scan(selected, quantity=quantity, bins=bins, times=times,
                                    inset_metric=inset_metric)


def load_scan_results_from_snapshot_npz(output_dir):
    """Load minimal scan_results objects from saved snapshots_tau_*.npz files.

    This allows the reduced PDF-difference figures to be regenerated without
    rerunning the Monte Carlo simulation. Only snapshot-based diagnostics are
    available from these lightweight objects.
    """
    import glob
    files = sorted(glob.glob(os.path.join(output_dir, "snapshots_tau_*.npz")))
    results = []
    for path in files:
        data = np.load(path, allow_pickle=True)
        settings = json.loads(str(data["settings_json"][0])) if "settings_json" in data else {}
        agg = {
            "name": format_case_name(float(settings.get("tau_c", data.get("tau_c", [np.nan])[0]))),
            "N": data["N"],
            "settings": settings,
            "snapshots_phi": {},
            "snapshots_zeta": {},
            "snapshots_zeta_linear": {},
        }
        for key in data.files:
            if key.startswith("phi_idx_"):
                agg["snapshots_phi"][int(key.split("_")[-1])] = data[key]
            elif key.startswith("zeta_idx_"):
                agg["snapshots_zeta"][int(key.split("_")[-1])] = data[key]
            elif key.startswith("zeta_linear_idx_"):
                agg["snapshots_zeta_linear"][int(key.split("_")[-1])] = data[key]
        results.append(agg)
    results = sorted(results, key=lambda a: float(a["settings"].get("tau_c", 0.0)))
    return results


def replot_selected_pdf_differences_from_npz(output_dir, selected_tau_c=SELECTED_PDF_DIFFERENCE_TAU_C_VALUES,
                                             quantities=("phi", "zeta"), times=SELECTED_PDF_DIFFERENCE_TIMES,
                                             prefix="selected_pdf_difference"):
    """Standalone replotter for less crowded PDF-difference figures from NPZ snapshots."""
    scan_results = load_scan_results_from_snapshot_npz(output_dir)
    if not scan_results:
        raise RuntimeError(f"No snapshots_tau_*.npz files found in {output_dir}")
    for quantity in quantities:
        plot_pdf_difference_scan_selected(scan_results, quantity=quantity, times=times,
                                          selected_tau_c=selected_tau_c, inset_metric="js")
    return save_all_open_figures(output_dir, prefix=prefix, close=CAMPAIGN_CLOSE_FIGURES)


def analyze_dn_convergence_campaign(campaign, campaign_results, output_dir):
    """Numerical convergence analysis comparing each dN to the finest dN."""
    os.makedirs(output_dir, exist_ok=True)
    dN_values = sorted([float(x) for x in campaign.get("dN_values", [DEFAULT_DN])])
    tau_values = [float(x) for x in campaign.get("tau_c_values", TAU_C_VALUES)]
    finest_dN = min(dN_values)
    rows = []

    def find_result(tau, dN):
        matches = [agg for agg in campaign_results
                   if abs(float(agg["settings"].get("tau_c", np.nan)) - tau) < 1e-12
                   and abs(float(agg["settings"].get("dN", np.nan)) - dN) < 1e-15]
        return matches[0] if matches else None

    for quantity in ("phi", "zeta"):
        snap_key = _snapshot_key_for_quantity(quantity)
        for t in PDF_TIMES:
            for tau in tau_values:
                ref = find_result(tau, finest_dN)
                if ref is None:
                    continue
                ref_idx = int(np.argmin(np.abs(ref["N"] - t)))
                ref_vals = ref.get(snap_key, {}).get(ref_idx, np.array([]))
                if ref_vals.size == 0:
                    continue
                for dN_val in dN_values:
                    agg = find_result(tau, dN_val)
                    if agg is None:
                        continue
                    idx = int(np.argmin(np.abs(agg["N"] - t)))
                    vals = agg.get(snap_key, {}).get(idx, np.array([]))
                    if vals.size == 0:
                        continue
                    djs, djs_dist = js_divergence_from_samples(vals, ref_vals)
                    rows.append({
                        "quantity": quantity,
                        "N_target": float(t),
                        "N_actual": float(agg["N"][idx]),
                        "tau_c": float(tau),
                        "dN": float(dN_val),
                        "dN_reference": float(finest_dN),
                        "B0": float(agg["settings"].get("B0", np.nan)),
                        "M": int(vals.size),
                        "wasserstein_vs_finest_dN": float(wasserstein_1d_from_samples(vals, ref_vals)),
                        "js_divergence_vs_finest_dN": float(djs),
                        "js_distance_vs_finest_dN": float(djs_dist),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "skew": float(safe_skewness(vals)),
                        "excess_kurtosis": float(safe_excess_kurtosis(vals)),
                    })

    save_dict_rows(rows, output_dir=output_dir, filename="numerical_dN_convergence_diagnostics.csv")

    # Reproduce compact convergence plots similar to earlier diagnostics.
    for quantity in ("phi", "zeta"):
        for t in PDF_TIMES:
            fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.8), sharex=True, constrained_layout=True)
            for tau in tau_values:
                sub = [r for r in rows if r["quantity"] == quantity and abs(r["N_target"] - t) < 1e-12
                       and abs(r["tau_c"] - tau) < 1e-12]
                if not sub:
                    continue
                sub = sorted(sub, key=lambda r: r["dN"])
                xs = np.array([r["dN"] for r in sub])
                w1 = np.array([r["wasserstein_vs_finest_dN"] for r in sub])
                djs = np.array([r["js_distance_vs_finest_dN"] for r in sub])
                axes[0].plot(xs, w1, marker="o", lw=1.6, label=fr"$\tau_c={tau:g}$")
                axes[1].plot(xs, djs, marker="o", lw=1.6, label=fr"$\tau_c={tau:g}$")
            axes[0].set_ylabel(r"$W_1$ vs finest $dN$")
            axes[0].set_title(fr"Numerical convergence of {quantity} PDFs at $N\simeq {t:g}$")
            axes[0].legend(fontsize=9, ncol=2)
            axes[1].set_xlabel(r"time step $dN$")
            axes[1].set_ylabel(r"$d_{{JS}}$ vs finest $dN$")
            axes[1].legend(fontsize=9, ncol=2)
    save_snapshot_npz(campaign_results, output_dir=output_dir)
    figs = save_all_open_figures(output_dir, prefix=campaign["label"], close=CAMPAIGN_CLOSE_FIGURES)
    print(f"Saved {len(figs)} convergence figures for {campaign['label']} in {output_dir}")
    return rows


def analyze_b0_campaign(campaign, campaign_results, output_dir):
    """Analyze B0-sensitivity by running standard tau diagnostics for each B0 group."""
    os.makedirs(output_dir, exist_ok=True)
    all_summary_rows = []
    for b0_val in campaign.get("B0_values", []):
        group = [agg for agg in campaign_results if abs(float(agg["settings"].get("B0", np.nan)) - float(b0_val)) < 1e-15]
        group = sorted(group, key=lambda a: float(a["settings"].get("tau_c", 0.0)))
        if not group:
            continue
        subdir = os.path.join(output_dir, f"B0_{_safe_float_label(b0_val)}")
        pseudo_campaign = dict(campaign)
        pseudo_campaign["label"] = f"{campaign['label']}_B0_{_safe_float_label(b0_val)}"
        analyze_tau_campaign(pseudo_campaign, group, subdir)
        all_summary_rows.extend(snapshot_extended_summary_table(group))
    save_dict_rows(all_summary_rows, output_dir=output_dir, filename="B0_sensitivity_extended_summary.csv")
    # Snapshot NPZ files are saved inside each B0_* subdirectory. Do not also
    # save them at the parent level because filenames include tau_c but not B0.


def analyze_tau_campaign(campaign, scan_results, output_dir):
    """Run the standard EPJC diagnostics for a tau-scan campaign."""
    os.makedirs(output_dir, exist_ok=True)
    phi_diag = plot_pdf_difference_scan(scan_results, quantity="phi", inset_metric="js")
    zeta_diag = plot_pdf_difference_scan(scan_results, quantity="zeta", inset_metric="js")
    # Less crowded paper-ready versions using selected tau_c values only.
    plot_pdf_difference_scan_selected(scan_results, quantity="phi", inset_metric="js")
    plot_pdf_difference_scan_selected(scan_results, quantity="zeta", inset_metric="js")
    plot_js_distance_vs_tau(scan_results, quantity="phi")
    plot_js_distance_vs_tau(scan_results, quantity="zeta")
    plot_tail_diagnostics_vs_tau(scan_results, quantity="phi")
    plot_tail_diagnostics_vs_tau(scan_results, quantity="zeta")
    plot_white_reference_survival(scan_results, quantity="zeta", abs_value=True)
    plot_white_reference_tail_ratios(scan_results, quantity="zeta", tail_type="abs")
    plot_white_reference_quantile_ratios(scan_results, quantity="zeta", mode="abs")
    plot_terminal_summary_vs_tau(scan_results)
    plot_increment_acf_scan(scan_results)

    zeta_tail_rows = direct_standardized_tail_table(scan_results, quantity="zeta")
    zeta_lin_tail_rows = direct_standardized_tail_table(scan_results, quantity="zeta_linear")
    zeta_white_ref_tail_rows = direct_white_reference_tail_table(scan_results, quantity="zeta")
    zeta_white_ref_quantile_rows = white_reference_quantile_table(scan_results, quantity="zeta")
    extended_summary_rows = snapshot_extended_summary_table(scan_results)

    save_standardized_tail_table(zeta_tail_rows, output_dir=output_dir,
                                 filename="zeta_deltaN_standardized_tail_diagnostics.csv")
    save_standardized_tail_table(zeta_lin_tail_rows, output_dir=output_dir,
                                 filename="zeta_linear_standardized_tail_diagnostics.csv")
    save_distribution_diagnostics_table(phi_diag, quantity="phi", output_dir=output_dir)
    save_distribution_diagnostics_table(zeta_diag, quantity="zeta", output_dir=output_dir)
    save_dict_rows(zeta_white_ref_tail_rows, output_dir=output_dir,
                   filename="zeta_deltaN_white_reference_tail_diagnostics.csv")
    save_dict_rows(zeta_white_ref_quantile_rows, output_dir=output_dir,
                   filename="zeta_deltaN_white_reference_quantile_diagnostics.csv")
    save_dict_rows(extended_summary_rows, output_dir=output_dir,
                   filename="extended_snapshot_distribution_summary.csv")
    save_snapshot_npz(scan_results, output_dir=output_dir)
    figs = save_all_open_figures(output_dir, prefix=campaign["label"], close=CAMPAIGN_CLOSE_FIGURES)
    print(f"Saved {len(figs)} figures for {campaign['label']} in {output_dir}")


def analyze_beta_campaign(campaign, campaign_results, output_dir):
    """Run beta-sensitivity summaries for a beta campaign."""
    os.makedirs(output_dir, exist_ok=True)
    all_rows = []
    taus = list(campaign.get("tau_c_values", [0.0]))
    cases = list(campaign.get("cases", []))
    for tau_c in taus:
        beta_results = []
        for case in cases:
            name = campaign_case_name(campaign, case, tau_c)
            match = [agg for agg in campaign_results if agg["name"] == name]
            if match:
                beta_results.append(match[0])
        if not beta_results:
            continue
        rows = beta_test_summary_rows(beta_results, tau_c=tau_c, quantity="zeta")
        all_rows.extend(rows)
        plot_beta_closure_summary(beta_results, tau_c=tau_c, quantity="zeta", time=PDF_TIMES[-1])
        save_snapshot_npz(beta_results, output_dir=os.path.join(output_dir, f"snapshots_tau_{str(tau_c).replace('.', 'p')}"))

    save_dict_rows(all_rows, output_dir=output_dir, filename="beta_closure_sensitivity_diagnostics.csv")
    figs = save_all_open_figures(output_dir, prefix=campaign["label"], close=CAMPAIGN_CLOSE_FIGURES)
    print(f"Saved {len(figs)} beta figures for {campaign['label']} in {output_dir}")


def _mahbub_snapshot(agg, time, quantity="zeta"):
    """Return the nearest stored snapshot and its actual e-fold time."""
    key = _snapshot_key_for_quantity(quantity)
    idx = int(np.argmin(np.abs(np.asarray(agg["N"]) - float(time))))
    values = np.asarray(agg.get(key, {}).get(idx, np.array([])), dtype=float)
    return values, float(agg["N"][idx]), idx


def _mahbub_case_kernel(agg):
    return str(agg["settings"].get("source_kernel", "ou"))


def _mahbub_metric_triplet(values, white_values,
                            r_threshold=MAHBUB_DE_R_THRESHOLD,
                            q_prob=MAHBUB_DE_Q_PROB):
    """Return d_JS, R3, and the absolute white-reference Q_0.99 ratio."""
    values = np.asarray(values, dtype=float)
    white_values = np.asarray(white_values, dtype=float)
    _, d_js = js_divergence_from_samples(values, white_values)
    mu0 = float(np.mean(white_values))
    sigma0 = float(np.std(white_values, ddof=1))
    if not np.isfinite(sigma0) or sigma0 <= 0.0:
        return float(d_js), np.nan, np.nan
    nu0_white = (white_values - mu0) / sigma0
    nu0_case = (values - mu0) / sigma0
    p0 = float(np.mean(np.abs(nu0_white) > float(r_threshold)))
    p_case = float(np.mean(np.abs(nu0_case) > float(r_threshold)))
    q0 = float(np.quantile(np.abs(nu0_white), float(q_prob)))
    q_case = float(np.quantile(np.abs(nu0_case), float(q_prob)))
    return (
        float(d_js),
        p_case / p0 if p0 > 0.0 else np.nan,
        q_case / q0 if q0 > 0.0 else np.nan,
    )


def compute_mahbub_de_comparison_metrics(results,
                                         times=MAHBUB_DE_REPORT_TIMES,
                                         quantity="zeta"):
    """Paper table for matched OU and Mahbub--De source kernels.

    d_JS is the Jensen--Shannon *distance* sqrt(D_JS), not the divergence.
    R3 and Q0.99 use fixed white-reference standardization and |nu_0|, matching
    the two-sided tail convention of the existing paper diagnostics.
    """
    if not results:
        return []
    white_matches = [r for r in results if _mahbub_case_kernel(r) == "white"]
    if len(white_matches) != 1:
        raise ValueError("Mahbub comparison requires exactly one white reference")
    white = white_matches[0]
    by_kernel_tau = {
        (_mahbub_case_kernel(r), float(r["settings"].get("tau_c", 0.0))): r
        for r in results
    }
    white_runs_by_seed = {int(r["seed"]): r for r in white.get("runs", [])}
    rows = []

    for time in times:
        white_values, actual_time, _ = _mahbub_snapshot(white, time, quantity)
        if white_values.size == 0:
            continue
        for agg in results:
            kernel = _mahbub_case_kernel(agg)
            tau = float(agg["settings"].get("tau_c", 0.0))
            values, _, _ = _mahbub_snapshot(agg, time, quantity)
            if values.size == 0:
                continue
            d_js, r3, q_ratio = _mahbub_metric_triplet(values, white_values)

            d_js_pair = 0.0 if kernel in ("white", "ou") else np.nan
            matched_ou = by_kernel_tau.get(("ou", tau)) if kernel == "mahbub_de" else None
            if matched_ou is not None:
                ou_values, _, _ = _mahbub_snapshot(matched_ou, time, quantity)
                if ou_values.size:
                    _, d_js_pair = js_divergence_from_samples(values, ou_values)

            # Independent-seed scatter is reported as a numerical uncertainty.
            seed_metrics = []
            pair_seed_distances = []
            matched_ou_runs = (
                {int(r["seed"]): r for r in matched_ou.get("runs", [])}
                if matched_ou is not None else {}
            )
            for run in agg.get("runs", []):
                seed = int(run["seed"])
                white_run = white_runs_by_seed.get(seed)
                if white_run is None:
                    continue
                run_values, _, _ = _mahbub_snapshot(run, time, quantity)
                white_run_values, _, _ = _mahbub_snapshot(white_run, time, quantity)
                if run_values.size and white_run_values.size:
                    seed_metrics.append(_mahbub_metric_triplet(run_values, white_run_values))
                if kernel == "mahbub_de" and seed in matched_ou_runs:
                    ou_run_values, _, _ = _mahbub_snapshot(
                        matched_ou_runs[seed], time, quantity
                    )
                    if run_values.size and ou_run_values.size:
                        _, pair_distance = js_divergence_from_samples(
                            run_values, ou_run_values
                        )
                        pair_seed_distances.append(float(pair_distance))

            seed_metrics = np.asarray(seed_metrics, dtype=float)
            if seed_metrics.ndim == 2 and seed_metrics.shape[0] > 1:
                seed_se = np.nanstd(seed_metrics, axis=0, ddof=1) / np.sqrt(seed_metrics.shape[0])
            else:
                seed_se = np.zeros(3, dtype=float)
            if len(pair_seed_distances) > 1:
                pair_seed_se = float(
                    np.std(pair_seed_distances, ddof=1) / np.sqrt(len(pair_seed_distances))
                )
            else:
                pair_seed_se = 0.0

            rows.append({
                "quantity": quantity,
                "N_target": float(time),
                "N_actual": actual_time,
                "kernel": kernel,
                "tau_int": tau,
                "n": (
                    float(agg["settings"].get("mahbub_n"))
                    if agg["settings"].get("mahbub_n") is not None else np.nan
                ),
                "B0": float(agg["settings"].get("B0", np.nan)),
                "M": int(values.size),
                "d_JS_to_white": float(d_js),
                "d_JS_to_white_seed_SE": float(seed_se[0]),
                "d_JS_to_matched_OU": float(d_js_pair),
                "d_JS_to_matched_OU_seed_SE": pair_seed_se,
                "R3_abs_white_reference": float(r3),
                "R3_seed_SE": float(seed_se[1]),
                "Q099_abs_white_reference_ratio": float(q_ratio),
                "Q099_seed_SE": float(seed_se[2]),
                "R_definition": f"P(|nu0|>{MAHBUB_DE_R_THRESHOLD:g})/P0",
                "Q_definition": f"Q_|nu0|({MAHBUB_DE_Q_PROB:g})/Q0",
                "d_JS_definition": "sqrt(Jensen-Shannon divergence)",
            })
    return rows


def mahbub_de_kernel_validation_rows(tau_values=MAHBUB_DE_TAU_INT_VALUES,
                                     B0_value=B0, dN=DEFAULT_DN,
                                     base_order=MAHBUB_DE_BASE_ORDER,
                                     use_tail_pole=MAHBUB_DE_USE_TAIL_POLE):
    """Deterministic covariance and normalization audit for the cascade."""
    rows = []
    for tau in tau_values:
        n = 2.0 / float(tau)
        cascade = build_mahbub_de_discrete_cascade(
            n, B0_value, dN, base_order, use_tail_pole
        )
        lags = np.linspace(0.0, 4.0 * float(tau), 401)
        exact = mahbub_de_covariance(lags, n, B0_value)
        approx = mahbub_de_cascade_covariance(lags, cascade)
        c0_exact = float(exact[0])
        c0_approx = float(approx[0])
        relative_l2 = float(np.sqrt(
            _trapezoid((approx - exact) ** 2, lags)
            / _trapezoid(exact ** 2, lags)
        ))
        rows.append({
            "tau_int_target": float(tau),
            "n": n,
            "B0": float(B0_value),
            "dN": float(dN),
            "base_order": int(base_order),
            "state_dimension": int(cascade["rates"].size),
            "tail_pole": bool(use_tail_pole),
            "tail_calibrated_to_C0": bool(cascade["calibrate_tail_to_c0"]),
            "tail_rate_over_n": float(cascade["tail_rate_factor"]),
            "integrated_strength_target": float(B0_value) ** 2,
            "integrated_strength_cascade": float(B0_value) ** 2,
            "integrated_strength_relative_error": 0.0,
            "C0_target": c0_exact,
            "C0_cascade": c0_approx,
            "C0_relative_error": c0_approx / c0_exact - 1.0,
            "tau_int_cascade": float(B0_value) ** 2 / (2.0 * c0_approx),
            "tau_int_relative_error": (
                float(B0_value) ** 2 / (2.0 * c0_approx * float(tau)) - 1.0
            ),
            "covariance_relative_L2_0_to_4tau": relative_l2,
            "covariance_max_abs_error_over_C0": float(
                np.max(np.abs(approx - exact)) / c0_exact
            ),
        })
    return rows


def plot_mahbub_de_kernel_validation(tau_values=MAHBUB_DE_TAU_INT_VALUES,
                                     B0_value=B0, dN=DEFAULT_DN,
                                     base_order=MAHBUB_DE_BASE_ORDER,
                                     use_tail_pole=MAHBUB_DE_USE_TAIL_POLE):
    """Paper-style target/cascade/OU covariance comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.18, 0.82, len(tau_values)))
    scaled_lag = np.linspace(0.0, 4.0, 401)
    exact_universal = 1.0 / np.cosh(scaled_lag) ** 2
    ou_universal = np.exp(-scaled_lag)
    axes[0].plot(scaled_lag, exact_universal, color="black", lw=2.4,
                 label=r"Mahbub--De target $\mathrm{sech}^2(\Delta N/\tau_{\rm int})$")
    axes[0].plot(scaled_lag, ou_universal, color="0.55", lw=2.0, ls=":",
                 label=r"matched OU $e^{-\Delta N/\tau_{\rm int}}$")

    for color, tau in zip(colors, tau_values):
        n = 2.0 / float(tau)
        lags = scaled_lag * float(tau)
        cascade = build_mahbub_de_discrete_cascade(
            n, B0_value, dN, base_order, use_tail_pole
        )
        approx = mahbub_de_cascade_covariance(lags, cascade)
        exact = mahbub_de_covariance(lags, n, B0_value)
        approx_norm = approx / approx[0]
        exact_norm = exact / exact[0]
        axes[0].plot(
            scaled_lag, approx_norm, color=color, lw=1.7, ls="--",
            label=fr"cascade: $\tau_{{\rm int}}={tau:g}$, $n={n:g}$",
        )
        axes[1].plot(
            scaled_lag, approx_norm - exact_norm, color=color, lw=2.0,
            label=fr"$\tau_{{\rm int}}={tau:g}$",
        )

    axes[0].set_xlabel(r"scaled lag $|\Delta N|/\tau_{\rm int}$")
    axes[0].set_ylabel(r"normalized covariance $C(\Delta N)/C(0)$")
    axes[0].set_title("(a) matched colored-noise kernels")
    axes[0].legend(fontsize=8.5)
    axes[0].set_ylim(-0.02, 1.04)
    axes[1].axhline(0.0, color="black", lw=0.9, ls=":")
    axes[1].set_xlabel(r"scaled lag $|\Delta N|/\tau_{\rm int}$")
    axes[1].set_ylabel(r"$\rho_{\rm cascade}-\rho_{\rm target}$")
    axes[1].set_title("(b) rational-cascade error")
    axes[1].legend(fontsize=9)
    return fig


def _smoothed_histogram(values, edges, smooth_bins=1.15):
    hist, _ = np.histogram(values, bins=edges, density=True)
    radius = max(2, int(np.ceil(4.0 * smooth_bins)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / smooth_bins) ** 2)
    kernel /= np.sum(kernel)
    return np.convolve(hist, kernel, mode="same")


def plot_mahbub_de_pdf_comparison(results, times=MAHBUB_DE_REPORT_TIMES,
                                  quantity="zeta", bins=140):
    """Two-row PDF and signed-difference figure in the style of the manuscript."""
    white = next(r for r in results if _mahbub_case_kernel(r) == "white")
    fig, axes = plt.subplots(len(times), 2, figsize=(11.4, 4.0 * len(times)),
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    tau_values = sorted({
        float(r["settings"]["tau_c"]) for r in results
        if _mahbub_case_kernel(r) != "white"
    })
    colors = {tau: color for tau, color in zip(
        tau_values, plt.cm.plasma(np.linspace(0.18, 0.78, len(tau_values)))
    )}
    line_styles = {"ou": "--", "mahbub_de": "-."}

    for row, time in enumerate(times):
        ref_values, actual_time, _ = _mahbub_snapshot(white, time, quantity)
        mu0 = float(np.mean(ref_values))
        sigma0 = float(np.std(ref_values, ddof=1))
        standardized_sets = [(white, (ref_values - mu0) / sigma0)]
        for agg in results:
            if agg is white:
                continue
            values, _, _ = _mahbub_snapshot(agg, time, quantity)
            standardized_sets.append((agg, (values - mu0) / sigma0))
        pooled = np.concatenate([v for _, v in standardized_sets])
        lo, hi = np.quantile(pooled, [0.0005, 0.9995])
        extent = max(abs(float(lo)), abs(float(hi)), 4.0)
        edges = np.linspace(-extent, extent, int(bins) + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ref_hist = _smoothed_histogram(standardized_sets[0][1], edges)
        axes[row, 0].plot(centers, ref_hist, color="black", lw=2.4, label="white")
        for agg, nu0 in standardized_sets[1:]:
            kernel = _mahbub_case_kernel(agg)
            tau = float(agg["settings"]["tau_c"])
            hist = _smoothed_histogram(nu0, edges)
            label = ("OU" if kernel == "ou" else "Mahbub--De") + fr", $\tau_{{\rm int}}={tau:g}$"
            axes[row, 0].plot(
                centers, hist, color=colors[tau], ls=line_styles[kernel], lw=2.0,
                label=label,
            )
            axes[row, 1].plot(
                centers, hist - ref_hist, color=colors[tau],
                ls=line_styles[kernel], lw=2.0, label=label,
            )
        gaussian = np.exp(-0.5 * centers**2) / np.sqrt(2.0 * np.pi)
        axes[row, 0].plot(centers, gaussian, color="0.65", ls=":", lw=1.7,
                          label="Gaussian ref.")
        axes[row, 1].axhline(0.0, color="black", lw=0.9, ls=":")
        axes[row, 0].set_ylabel("density")
        axes[row, 1].set_ylabel(r"$\Delta P=P-P_0$")
        axes[row, 0].text(0.02, 0.92, fr"$N\simeq{actual_time:g}$",
                          transform=axes[row, 0].transAxes, va="top")
        axes[row, 1].text(0.02, 0.92, fr"$N\simeq{actual_time:g}$",
                          transform=axes[row, 1].transAxes, va="top")
    axes[0, 0].set_title(r"(a) white-reference curvature PDF $P(\nu_0)$")
    axes[0, 1].set_title(r"(b) signed PDF difference")
    axes[-1, 0].set_xlabel(r"$\nu_0=(\zeta-\langle\zeta\rangle_0)/\sigma_0$")
    axes[-1, 1].set_xlabel(r"$\nu_0=(\zeta-\langle\zeta\rangle_0)/\sigma_0$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.105), fontsize=9)
    return fig


def plot_mahbub_de_metric_summary(rows, times=MAHBUB_DE_REPORT_TIMES):
    """Compact 2x3 figure containing only d_JS, R3, and Q0.99/Q0.99(0)."""
    fig, axes = plt.subplots(len(times), 3, figsize=(12.6, 3.65 * len(times)),
                             constrained_layout=True, sharex="col")
    axes = np.atleast_2d(axes)
    metrics = [
        ("d_JS_to_white", "d_JS_to_white_seed_SE", r"$d_{\rm JS}(P,P_0)$"),
        ("R3_abs_white_reference", "R3_seed_SE", r"$R_3$"),
        ("Q099_abs_white_reference_ratio", "Q099_seed_SE",
         r"$Q_{0.99}/Q_{0.99}^{(0)}$"),
    ]
    styles = {
        "ou": dict(color="#1f77b4", marker="o", ls="-", label="OU"),
        "mahbub_de": dict(color="#d95f02", marker="s", ls="--", label="Mahbub--De"),
    }
    for row_idx, time in enumerate(times):
        for col_idx, (metric, error, ylabel) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            for kernel in ("ou", "mahbub_de"):
                sub = [r for r in rows if r["kernel"] == kernel
                       and abs(float(r["N_target"]) - float(time)) < 1e-12]
                sub = sorted(sub, key=lambda r: float(r["tau_int"]))
                if not sub:
                    continue
                x = np.asarray([r["tau_int"] for r in sub], dtype=float)
                y = np.asarray([r[metric] for r in sub], dtype=float)
                yerr = np.asarray([r[error] for r in sub], dtype=float)
                ax.errorbar(x, y, yerr=yerr, capsize=3, lw=1.8, ms=6,
                            **styles[kernel])
            if col_idx > 0:
                ax.axhline(1.0, color="0.45", lw=1.0, ls=":")
            else:
                ax.axhline(0.0, color="0.45", lw=1.0, ls=":")
            ax.set_ylabel(ylabel)
            if row_idx == len(times) - 1:
                ax.set_xlabel(r"matched $\tau_{\rm int}=2/n$")
            ax.set_title(fr"$N\simeq{time:g}$")
            if row_idx == 0 and col_idx == 0:
                ax.legend(frameon=False)
    return fig


def _save_png_atomic(fig, path, dpi=300):
    """Render a complete PNG in memory before atomically replacing the target."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    payload = buffer.getvalue()
    if len(payload) < 64 or not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError(f"Matplotlib did not produce a valid PNG payload for {path}")
    temporary_path = path + ".tmp"
    with open(temporary_path, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def write_mahbub_de_kernel_validation(output_dir=MAHBUB_DE_OUTPUT_DIR,
                                      dN=DEFAULT_DN):
    """Write the deterministic validation CSV and figure without Monte Carlo."""
    os.makedirs(output_dir, exist_ok=True)
    rows = mahbub_de_kernel_validation_rows(dN=dN)
    save_dict_rows(rows, output_dir=output_dir,
                   filename="mahbub_de_kernel_validation.csv")
    fig = plot_mahbub_de_kernel_validation(dN=dN)
    path = os.path.join(output_dir, "mahbub_de_kernel_validation.png")
    _save_png_atomic(fig, path)
    plt.close(fig)
    return rows, path


def run_mahbub_de_comparison(realizations=MAHBUB_DE_REALIZATIONS,
                             seeds=MAHBUB_DE_SEEDS,
                             dN=DEFAULT_DN,
                             Ntot=DEFAULT_NTOT,
                             output_dir=MAHBUB_DE_OUTPUT_DIR):
    """Run the matched white/OU/Mahbub--De paper comparison."""
    os.makedirs(output_dir, exist_ok=True)
    seeds = list(seeds)
    definitions = [{
        "name": "white reference", "kernel": "white", "tau": 0.0, "n": None,
    }]
    for tau in MAHBUB_DE_TAU_INT_VALUES:
        definitions.extend([
            {"name": fr"OU, tau_int={tau:g}", "kernel": "ou", "tau": float(tau), "n": None},
            {"name": fr"Mahbub-De, tau_int={tau:g}", "kernel": "mahbub_de",
             "tau": float(tau), "n": 2.0 / float(tau)},
        ])

    tasks = []
    ordered_names = []
    for definition in definitions:
        ordered_names.append(definition["name"])
        kwargs = dict(
            potential=POTENTIAL,
            phi0=PHI0,
            Ntot=float(Ntot),
            dN=float(dN),
            realizations=int(realizations),
            beta_eff=float(BETA_EFF),
            B0=float(B0),
            use_variable_H=USE_VARIABLE_H,
            zeta_nonlinear=ZETA_NONLINEAR,
            zeta_map=ZETA_MAP,
            zeta_mean_subtract=ZETA_MEAN_SUBTRACT,
            use_colored_noise=(definition["kernel"] != "white"),
            tau_c=float(definition["tau"]),
            source_kernel=("ou" if definition["kernel"] == "white" else definition["kernel"]),
            mahbub_n=definition["n"],
            mahbub_base_order=MAHBUB_DE_BASE_ORDER,
            mahbub_use_tail_pole=MAHBUB_DE_USE_TAIL_POLE,
            stop_at_end=False,
            zeta_reference=ZETA_REFERENCE,
            pdf_times=MAHBUB_DE_REPORT_TIMES,
            compute_increment_acf=False,
        )
        for seed in seeds:
            tasks.append((definition["name"], kwargs, int(seed)))

    print("\nMahbub--De matched-kernel comparison")
    print("-------------------------------------")
    print(f"tau_int values : {MAHBUB_DE_TAU_INT_VALUES}")
    print(f"n values       : {[2.0/t for t in MAHBUB_DE_TAU_INT_VALUES]}")
    print(f"report times   : {MAHBUB_DE_REPORT_TIMES}")
    print(f"M per seed     : {realizations}")
    print(f"seeds          : {seeds}")
    print(f"cascade        : {MAHBUB_DE_BASE_ORDER} exact poles + tail pole")
    print(f"jobs/workers   : {len(tasks)}/{min(CAMPAIGN_N_WORKERS, len(tasks))}")

    runs_by_name = {name: [] for name in ordered_names}
    if PARALLEL and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(CAMPAIGN_N_WORKERS, len(tasks))) as executor:
            future_to_task = {
                executor.submit(_run_single_case_worker, task): task for task in tasks
            }
            for future in as_completed(future_to_task):
                name, _, seed = future_to_task[future]
                run = future.result()
                runs_by_name[name].append(run)
                print(f"  finished {name}, seed {seed}")
    else:
        for task in tasks:
            name, _, seed = task
            runs_by_name[name].append(_run_single_case_worker(task))
            print(f"  finished {name}, seed {seed}")

    results = []
    for name in ordered_names:
        runs = sorted(runs_by_name[name], key=lambda run: int(run["seed"]))
        results.append(aggregate_completed_runs(name, runs))
    save_campaign_checkpoint("campaign_M_Mahbub_De_vs_OU", results, output_dir)

    validation_rows, validation_figure = write_mahbub_de_kernel_validation(
        output_dir=output_dir, dN=dN
    )
    metric_rows = compute_mahbub_de_comparison_metrics(results)
    save_dict_rows(metric_rows, output_dir=output_dir,
                   filename="mahbub_de_vs_OU_metrics_N2_N10.csv")
    pdf_fig = plot_mahbub_de_pdf_comparison(results)
    pdf_path = os.path.join(output_dir, "mahbub_de_vs_OU_zeta_PDFs_N2_N10.png")
    _save_png_atomic(pdf_fig, pdf_path)
    plt.close(pdf_fig)
    metric_fig = plot_mahbub_de_metric_summary(metric_rows)
    metric_path = os.path.join(output_dir, "mahbub_de_vs_OU_compact_metrics_N2_N10.png")
    _save_png_atomic(metric_fig, metric_path)
    plt.close(metric_fig)

    config = {
        "model_version": MODEL_VERSION,
        "kernel": "C_n(DeltaN)=B0^2*n/[2*(cosh(n*DeltaN)+1)]",
        "integrated_strength": "integral_{-inf}^{inf} C_n dDeltaN = B0^2",
        "matching": "tau_int=2/n=tau_c(OU)",
        "d_JS": "sqrt(Jensen-Shannon divergence), histogram range 0.001--0.999 pooled quantiles",
        "R3": "P(|nu0|>3)/P0(|nu0|>3), nu0 fixed by white mean and sigma",
        "Q099": "Q_0.99(|nu0|)/Q_0.99^(0)(|nu0|)",
        "report_times": list(MAHBUB_DE_REPORT_TIMES),
        "tau_int_values": list(MAHBUB_DE_TAU_INT_VALUES),
        "n_values": [2.0 / t for t in MAHBUB_DE_TAU_INT_VALUES],
        "B0": float(B0),
        "beta_eff": float(BETA_EFF),
        "dN": float(dN),
        "Ntot": float(Ntot),
        "realizations_per_seed": int(realizations),
        "seeds": seeds,
        "cascade_base_order": int(MAHBUB_DE_BASE_ORDER),
        "cascade_tail_pole": bool(MAHBUB_DE_USE_TAIL_POLE),
        "cascade_tail_calibrated_to_C0": bool(MAHBUB_DE_CALIBRATE_TAIL_TO_C0),
        "validation": validation_rows,
        "outputs": [validation_figure, pdf_path, metric_path],
    }
    config_path = os.path.join(output_dir, "mahbub_de_comparison_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    print(f"Mahbub--De comparison outputs written to: {output_dir}")
    return results, metric_rows


def run_campaign_suite():
    """Run the explicitly selected campaign profile."""
    print("Global campaign-suite summary")
    print("-----------------------------")
    print(f"Model version       : {MODEL_VERSION}")
    print(f"Potential          : {POTENTIAL}")
    print(f"phi0               : {PHI0}")
    print(f"dN, Ntot           : {DEFAULT_DN}, {DEFAULT_NTOT}")
    print(f"Correct OU norm    : {COLORED_OU_MATCH_WHITE_LIMIT}")
    print(f"Campaign workers   : {CAMPAIGN_N_WORKERS}")
    active_campaigns = build_campaign_suite()
    print(f"Campaigns          : {[c['label'] for c in active_campaigns]}")
    print_model_scale_audit()

    root = os.path.join(DIAGNOSTIC_OUTPUT_DIR, "campaign_suite")
    os.makedirs(root, exist_ok=True)
    for campaign in active_campaigns:
        output_dir = os.path.join(root, campaign["label"])
        results = run_campaign_parallel(campaign)
        save_campaign_checkpoint(campaign["label"], results, output_dir)
        if campaign.get("kind") == "tau_scan":
            analyze_tau_campaign(campaign, results, output_dir)
        elif campaign.get("kind") == "b0_scan":
            analyze_b0_campaign(campaign, results, output_dir)
        elif campaign.get("kind") == "dn_scan":
            analyze_dn_convergence_campaign(campaign, results, output_dir)
        elif campaign.get("kind") == "beta_scan":
            analyze_beta_campaign(campaign, results, output_dir)
        else:
            save_snapshot_npz(results, output_dir=output_dir)
    print("\nCampaign suite finished.")
    print(f"Outputs written below: {root}")


def run_numerical_self_tests(verbose=True):
    """Fast checks of the model definitions and both colored kernels."""
    checks = {}

    # Potential derivative and inflation-end condition.
    phi_test = 5.5
    h = 1e-6
    vp_fd = float((V(phi_test + h, "plateau") - V(phi_test - h, "plateau")) / (2.0 * h))
    vp_exact = float(Vp(phi_test, "plateau"))
    checks["plateau_Vp_relative_error"] = abs(vp_fd - vp_exact) / max(abs(vp_exact), 1e-300)
    if checks["plateau_Vp_relative_error"] > 2e-7:
        raise AssertionError("Plateau-potential derivative check failed")

    x_end = 1.0 / (1.0 + 2.0 / np.sqrt(3.0))
    phi_end_exact = -np.log(x_end) / plateau_a
    phi_end_numeric = find_phi_end("plateau")
    checks["phi_end_absolute_error"] = abs(phi_end_numeric - phi_end_exact)
    if checks["phi_end_absolute_error"] > 5e-5:
        raise AssertionError("epsilon_V=1 end-point check failed")

    # Exact OU transition: stationary endpoint variance and integrated forcing.
    sample_count = 150000
    tau_test = 0.3
    dN_test = 0.2
    B0_test = 0.7
    rng0 = np.random.default_rng(73531)
    rng_step = np.random.default_rng(73532)
    eta0 = rng0.normal(0.0, B0_test / np.sqrt(2.0 * tau_test), sample_count)
    eta1, integral = _exact_ou_step_and_integral(
        eta0, dN_test, tau_test, B0_test, rng_step
    )
    target_eta_var = B0_test**2 / (2.0 * tau_test)
    target_integral_var = B0_test**2 * (
        dN_test - tau_test * (1.0 - np.exp(-dN_test / tau_test))
    )
    target_cov = 0.5 * B0_test**2 * (1.0 - np.exp(-dN_test / tau_test))
    eta_var_rel = abs(np.var(eta1, ddof=1) / target_eta_var - 1.0)
    integral_var_rel = abs(np.var(integral, ddof=1) / target_integral_var - 1.0)
    cov_sample = np.cov(eta1, integral, ddof=1)[0, 1]
    cov_rel = abs(cov_sample / target_cov - 1.0)
    checks["ou_stationary_variance_relative_error"] = eta_var_rel
    checks["ou_integral_variance_relative_error"] = integral_var_rel
    checks["ou_endpoint_integral_cov_relative_error"] = cov_rel
    if max(eta_var_rel, integral_var_rel, cov_rel) > 0.02:
        raise AssertionError("Exact OU transition moment check failed")

    # Mahbub--De normalization, rational-cascade accuracy, and stationary step.
    n_md = 10.0
    tau_md = 2.0 / n_md
    dN_md = 1e-3
    B0_md = 0.7
    lag_grid = np.linspace(-20.0 * tau_md, 20.0 * tau_md, 40001)
    kernel_integral = float(_trapezoid(
        mahbub_de_covariance(lag_grid, n_md, B0_md), lag_grid
    ))
    checks["mahbub_kernel_integral_relative_error"] = abs(
        kernel_integral / B0_md**2 - 1.0
    )
    cascade = build_mahbub_de_discrete_cascade(
        n_md, B0_md, dN_md, MAHBUB_DE_BASE_ORDER, MAHBUB_DE_USE_TAIL_POLE
    )
    dc_gain = float(
        np.eye(cascade["L"].shape[0])[-1]
        @ np.linalg.solve(np.eye(cascade["L"].shape[0]) - cascade["L"], cascade["g"])
    )
    integrated_discrete = dN_md * dc_gain**2
    checks["mahbub_cascade_integrated_strength_relative_error"] = abs(
        integrated_discrete / B0_md**2 - 1.0
    )
    c0_md = float(cascade["stationary_covariance"][-1, -1])
    tau_md_discrete = B0_md**2 / (2.0 * c0_md)
    checks["mahbub_cascade_tau_int_relative_error"] = abs(
        tau_md_discrete / tau_md - 1.0
    )
    validation = mahbub_de_kernel_validation_rows(
        tau_values=[tau_md], B0_value=B0_md, dN=dN_md
    )[0]
    checks["mahbub_cascade_covariance_relative_L2"] = float(
        validation["covariance_relative_L2_0_to_4tau"]
    )
    if checks["mahbub_kernel_integral_relative_error"] > 2e-8:
        raise AssertionError("Mahbub--De analytic-kernel normalization failed")
    if checks["mahbub_cascade_integrated_strength_relative_error"] > 2e-10:
        raise AssertionError("Mahbub--De discrete integrated strength failed")
    if checks["mahbub_cascade_tau_int_relative_error"] > 0.01:
        raise AssertionError("Mahbub--De cascade correlation-time check failed")
    if checks["mahbub_cascade_covariance_relative_L2"] > 0.006:
        raise AssertionError("Mahbub--De rational covariance approximation failed")

    sample_count_md = 80000
    rng_md_init = np.random.default_rng(81231)
    rng_md_step = np.random.default_rng(81232)
    state_md = sample_stationary_mahbub_de_state(
        cascade, sample_count_md, rng_md_init
    )
    old_md = state_md[-1].copy()
    new_md, _ = _mahbub_de_step_and_integral(
        state_md, slice(None), sample_count_md, cascade, dN_md, rng_md_step
    )
    target_lag1 = float(
        np.eye(cascade["L"].shape[0])[-1]
        @ cascade["L"] @ cascade["stationary_covariance"]
        @ np.eye(cascade["L"].shape[0])[-1]
    )
    checks["mahbub_stationary_variance_relative_error"] = abs(
        np.var(new_md, ddof=1) / c0_md - 1.0
    )
    checks["mahbub_lag1_covariance_relative_error"] = abs(
        np.cov(old_md, new_md, ddof=1)[0, 1] / target_lag1 - 1.0
    )
    if max(
        checks["mahbub_stationary_variance_relative_error"],
        checks["mahbub_lag1_covariance_relative_error"],
    ) > 0.025:
        raise AssertionError("Mahbub--De stationary sampling/transition failed")

    # Regression check for end-surface crossings.  This specifically catches
    # the former mutable-boolean-mask shape mismatch.
    seed_children = np.random.SeedSequence(9917).spawn(3)
    end_run = langevin_ensemble_with_tau_c(
        phi0=1.0,
        realizations=2000,
        steps=100,
        dN=1e-3,
        beta_eff=0.0,
        B0=1e-3,
        use_variable_H=True,
        H0=H0,
        rng_vac=np.random.default_rng(seed_children[0]),
        rng_source=np.random.default_rng(seed_children[1]),
        rng_init=np.random.default_rng(seed_children[2]),
        keep_paths=0,
        potential="plateau",
        stop_at_end=True,
        use_colored_noise=False,
        tau_c=0.05,
        store_pdf_times_idx={49, 99},
        compute_increment_acf=False,
    )
    ended_fraction = float(np.mean(end_run["duration"] < 0.1))
    checks["end_surface_crossing_fraction"] = ended_fraction
    if ended_fraction <= 0.0:
        raise AssertionError("End-surface regression test did not exercise a crossing")

    # The nonlinear N_rem mapping must be monotone on its interpolation grid.
    nrem = build_Nrem_interpolator(PHI0, BETA_EFF, USE_VARIABLE_H, H0, POTENTIAL)
    min_nrem_increment = float(np.min(np.diff(nrem["Nrem_grid"])))
    checks["minimum_Nrem_grid_increment"] = min_nrem_increment
    if min_nrem_increment <= 0.0:
        raise AssertionError("N_rem interpolation is not strictly monotone")

    if verbose:
        print("Numerical self-tests passed")
        for key, value in checks.items():
            print(f"  {key}: {value:.6e}")
    return checks


def main():
    if RUN_CAMPAIGN_SUITE:
        run_campaign_suite()
        if not RUN_LEGACY_MAIN_AFTER_CAMPAIGNS:
            return

    print("Global parameter summary")
    print("------------------------")
    print(f"Model version      : {MODEL_VERSION}")
    print(f"Potential          : {POTENTIAL}")
    print(f"phi0               : {PHI0}")
    print(f"beta_eff (drift)   : {BETA_EFF}")
    print(f"B0                 : {B0}")
    print(f"tau_c values       : {TAU_C_VALUES}")
    print(f"dN, Ntot           : {DEFAULT_DN}, {DEFAULT_NTOT}")
    print(f"realizations       : {DEFAULT_REALIZATIONS}")
    print(f"seeds              : {SEEDS}")
    print(f"zeta map           : {ZETA_MAP}")
    print(f"zeta reference     : {ZETA_REFERENCE}")
    print(f"tail thresholds    : {ZETA_TAIL_NU_THRESHOLDS} sigma")
    print_model_scale_audit()

    scan_results = []
    for tau_c in TAU_C_VALUES:
        agg = aggregate_runs(
            name=format_case_name(tau_c),
            case_kwargs=make_case_kwargs(tau_c, stop_at_end=False),
            seeds=SEEDS,
        )
        summarize_terminal_values(agg)
        scan_results.append(agg)
        if SHOW_INDIVIDUAL_CASE_PLOTS:
            plot_random_walk_style(agg, relative=True)

    import pickle
    with open("scan_results_checkpoint.pkl", "wb") as f:
        pickle.dump(scan_results, f)
    print("Saved checkpoint before duration scan: scan_results_checkpoint.pkl")

    # stop_at_end duration scan
    duration_results = []
    for tau_c in TAU_C_VALUES:
        agg = aggregate_runs(
            name=format_case_name(tau_c),
            case_kwargs=make_case_kwargs(tau_c, stop_at_end=True),
            seeds=SEEDS,
        )
        duration_results.append(agg)
    import pickle

    with open("scan_results_checkpoint.pkl", "wb") as f:
        pickle.dump(scan_results, f)
    
    print("Saved checkpoint: scan_results_checkpoint.pkl")
    
    # scan plots
    plot_scan_moments(scan_results, quantity="skew_phi")
    plot_scan_moments(scan_results, quantity="kurt_phi")
    plot_scan_moments(scan_results, quantity="skew_zeta")
    plot_scan_moments(scan_results, quantity="kurt_zeta")
    plot_pdf_slices_scan(scan_results, quantity="phi")
    plot_pdf_slices_scan(scan_results, quantity="zeta")
    # Figure A: signed PDF differences relative to tau_c = 0 plus inset diagnostics
    phi_diag = plot_pdf_difference_scan(scan_results, quantity="phi", inset_metric="js")
    zeta_diag = plot_pdf_difference_scan(scan_results, quantity="zeta", inset_metric="js")
    # Less crowded paper-ready versions using selected tau_c values only.
    plot_pdf_difference_scan_selected(scan_results, quantity="phi", inset_metric="js")
    plot_pdf_difference_scan_selected(scan_results, quantity="zeta", inset_metric="js")
    # Information-geometric JS distances and tail-sensitive scalar summaries vs tau_c
    phi_js_diag = plot_js_distance_vs_tau(scan_results, quantity="phi")
    zeta_js_diag = plot_js_distance_vs_tau(scan_results, quantity="zeta")
    plot_tail_diagnostics_vs_tau(scan_results, quantity="phi")
    plot_tail_diagnostics_vs_tau(scan_results, quantity="zeta")

    # EPJC-friendly direct standardized tail probabilities: P(|nu_zeta|>nu_c), counts, errors, ratios.
    zeta_tail_rows = plot_standardized_tail_ratios(scan_results, quantity="zeta")
    zeta_lin_tail_rows = direct_standardized_tail_table(scan_results, quantity="zeta_linear")

    # White-reference diagnostics: thresholds are fixed by the Markovian reference
    # mean and standard deviation, so broadening relative to white noise is retained.
    zeta_white_ref_tail_rows = plot_white_reference_tail_ratios(scan_results, quantity="zeta", tail_type="abs")
    zeta_white_ref_upper_tail_rows = direct_white_reference_tail_table(scan_results, quantity="zeta")
    zeta_white_ref_quantile_rows = plot_white_reference_quantile_ratios(scan_results, quantity="zeta", mode="abs")
    plot_white_reference_survival(scan_results, quantity="zeta", abs_value=True)

    # Figure B: direct memory diagnostic
    plot_increment_acf_scan(scan_results)
    plot_duration_hist_scan(duration_results)
    duration_diag, _ = plot_duration_publication_figure(
        duration_results,
        save_path=PUBLICATION_FIGURE_NAME if SAVE_PUBLICATION_FIGURE else None,
    )
    plot_terminal_summary_vs_tau(scan_results)

    print_tail_diagnostics_table(phi_diag, quantity="phi")
    print_tail_diagnostics_table(zeta_diag, quantity="zeta")
    print_standardized_tail_table(zeta_tail_rows, title="Direct standardized nonlinear delta-N zeta tail diagnostics")
    print_standardized_tail_table(zeta_lin_tail_rows, title="Direct standardized linear zeta tail diagnostics / consistency check")
    print_white_reference_tail_table(zeta_white_ref_tail_rows, title="White-reference nonlinear delta-N zeta tail diagnostics")
    print_duration_diagnostics_table(duration_diag)

    beta_closure_rows = []
    if RUN_BETA_CLOSURE_TEST:
        beta_closure_rows = run_beta_closure_tests()

    if SAVE_DIAGNOSTIC_TABLES:
        path1 = save_standardized_tail_table(zeta_tail_rows, filename="zeta_deltaN_standardized_tail_diagnostics.csv")
        path2 = save_standardized_tail_table(zeta_lin_tail_rows, filename="zeta_linear_standardized_tail_diagnostics.csv")
        path3 = save_distribution_diagnostics_table(phi_diag, quantity="phi")
        path4 = save_distribution_diagnostics_table(zeta_diag, quantity="zeta")
        path5 = save_dict_rows(zeta_white_ref_tail_rows, filename="zeta_deltaN_white_reference_tail_diagnostics.csv")
        path6 = save_dict_rows(zeta_white_ref_quantile_rows, filename="zeta_deltaN_white_reference_quantile_diagnostics.csv")
        snapshot_paths = save_snapshot_npz(scan_results)
        print(f"\nSaved diagnostic tables to: {path1}, {path2}")
        print(f"Saved PDF-distance/JS diagnostics to: {path3}, {path4}")
        print(f"Saved white-reference tail/quantile diagnostics to: {path5}, {path6}")
        print(f"Saved snapshot NPZ files: {len(snapshot_paths)} files in {DIAGNOSTIC_OUTPUT_DIR}/")

    print("\nInterpretation")
    print("--------------")
    print("- Edit B0 and TAU_C_VALUES in the global block to control the size of colored-noise effects.")
    print("- tau_c=0 is treated as the white-noise reference; tau_c>0 switches on OU colored additive noise.")
    print("- The increment autocorrelation is the cleanest direct memory diagnostic.")
    print("- The PDF slices and resolved duration KDEs show where memory becomes dynamically relevant.")
    print("- New EPJC diagnostics use nonlinear delta-N zeta by default and report direct standardized tail counts.")
    print("- JS diagnostics report an information-geometric PDF distance complementary to W1 and tail counts.")
    print("- Optional beta_eff tests vary only the deterministic drift closure; B0 remains independent.")
    print("- White-reference tail diagnostics use the white-noise mean/sigma as fixed thresholds; these retain broadening relative to the Markovian baseline.")
    print("- The per-case standardized tails mostly test shape after rescaling; compare both diagnostics in the paper.")
    print("- With M=1e4, |nu|>4 tails will be noisy; use M=5e4--2e5 for final tail claims.")

    plt.show()


def _command_line():
    parser = argparse.ArgumentParser(
        description=(
            "Verified beta_eff/B0-separated stochastic-inflation campaigns, "
            "including a matched OU versus Mahbub--De kernel test"
        )
    )
    parser.add_argument(
        "--run-campaigns",
        action="store_true",
        help="run the active campaign profile after the numerical self-tests",
    )
    parser.add_argument(
        "--list-campaigns",
        action="store_true",
        help="print the active campaign labels without running them",
    )
    parser.add_argument(
        "--run-mahbub-test",
        action="store_true",
        help=(
            "run the production Mahbub--De versus matched-OU comparison and "
            "write the N=2,10 figures/tables"
        ),
    )
    parser.add_argument(
        "--quick-mahbub-test",
        action="store_true",
        help=(
            "run a reduced-statistics Mahbub--De smoke campaign "
            "(M=2000, one seed, dN=2e-4)"
        ),
    )
    parser.add_argument(
        "--plot-mahbub-kernel",
        action="store_true",
        help="write only the deterministic Mahbub--De kernel validation figure/CSV",
    )
    parser.add_argument(
        "--skip-self-tests",
        action="store_true",
        help="skip startup self-tests (not recommended for production)",
    )
    args = parser.parse_args()

    if not args.skip_self_tests:
        run_numerical_self_tests(verbose=True)

    if args.list_campaigns:
        for campaign in build_campaign_suite():
            print(campaign["label"])
        print("campaign_M_Mahbub_De_vs_OU (use --run-mahbub-test)")
        return

    if args.plot_mahbub_kernel:
        rows, path = write_mahbub_de_kernel_validation()
        print(f"Wrote Mahbub--De kernel validation: {path}")
        for row in rows:
            print(row)
        return

    if args.quick_mahbub_test:
        run_mahbub_de_comparison(
            realizations=2000,
            seeds=[MAHBUB_DE_SEEDS[0]],
            dN=2e-4,
            Ntot=10.2,
            output_dir=MAHBUB_DE_OUTPUT_DIR + "_quick",
        )
        return

    if args.run_mahbub_test:
        run_mahbub_de_comparison()
        return

    if args.run_campaigns:
        main()
        return

    print("No expensive campaign was started.")
    print("Use --list-campaigns to inspect the active profile.")
    print("Use --run-campaigns to launch it explicitly.")
    print("Use --plot-mahbub-kernel for the deterministic kernel audit.")
    print("Use --run-mahbub-test for the matched OU/Mahbub--De paper campaign.")


if __name__ == "__main__":
    _command_line()
