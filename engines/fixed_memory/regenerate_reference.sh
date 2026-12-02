#!/usr/bin/env bash
# OUT ROOT1 [ROOT2 ...]: use original complete v5 fixed-N campaign roots.
set -euo pipefail
PACKAGE_DIR=$(cd "$(dirname "$0")" && pwd)
source "$PACKAGE_DIR/select_python.sh"
OUT=${1:?output directory required};shift
if [[ $# -eq 0 ]]; then echo 'Supply original v5 roots containing manifest.json and job outputs' >&2;exit 2;fi
exec "$PYTHON_BIN" "$PACKAGE_DIR/paper_figures.py" "$@" --out "$OUT"
