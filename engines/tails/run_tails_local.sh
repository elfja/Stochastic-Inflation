#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR=$(cd "$(dirname "$0")" && pwd)
source "$PACKAGE_DIR/select_python.sh"
ROOT=${1:-runs/tail_smoke}
read -r STAGE COUNT <<< "$("$PYTHON_BIN" "$PACKAGE_DIR/tail_prepare.py" smoke "$ROOT")"
for ((i=0;i<COUNT;i++)); do "$PYTHON_BIN" "$ROOT/code/tail_run.py" "$ROOT" "$STAGE" "$i"; done
"$PYTHON_BIN" "$ROOT/code/tail_analyze.py" "$ROOT" "$STAGE" --bootstrap 100
