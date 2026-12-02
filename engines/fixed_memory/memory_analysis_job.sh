#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?campaign root required}
: "${PYTHON_BIN:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PYTHON_BIN" "$ROOT/code/analyze_memory.py" "$ROOT"
