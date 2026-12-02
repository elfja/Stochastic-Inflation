#!/bin/bash
#SBATCH --job-name=stoch_v5_analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Core diagnostics retained alongside the v5 report.
srun "${PYTHON_BIN:?}" -u analyze.py "$1"
srun "$PYTHON_BIN" -u finish_campaign.py "$1"
