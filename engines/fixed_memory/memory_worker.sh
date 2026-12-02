#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?campaign root required}
: "${PYTHON_BIN:?submit_memory.sh exports PYTHON_BIN}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$PYTHON_BIN" "$ROOT/code/run_memory.py" --manifest "$ROOT/manifest.json" --index "${SLURM_ARRAY_TASK_ID:?}" --out "$ROOT"
