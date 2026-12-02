#!/bin/bash
#SBATCH --job-name=stoch_v5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
srun "${PYTHON_BIN:?Run submit_revision.sh}" -u run.py --manifest "$1/manifest.json" --index "${SLURM_ARRAY_TASK_ID:?}" --out "$1"
