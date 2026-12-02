#!/usr/bin/env bash
#SBATCH --job-name=stoch-reproduce
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
campaign_name=${1:?campaign name required}
run_directory=${2:?prepared output directory required}
: "${SLURM_ARRAY_TASK_ID:?submit this script as a Slurm array}"
: "${PYTHON_BIN:?export PYTHON_BIN to your activated Python executable}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
"$PYTHON_BIN" tools/reproduce.py run "$campaign_name" --out "$run_directory" --index "$SLURM_ARRAY_TASK_ID"
