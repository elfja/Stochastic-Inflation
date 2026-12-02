#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR=$(cd "$(dirname "$0")" && pwd)
source "$PACKAGE_DIR/select_python.sh"
PROFILE=${1:-smoke};SUITE=${2:-all};OUT=${3:-runs/memory_smoke}
COUNT=$("$PYTHON_BIN" "$PACKAGE_DIR/campaign_memory.py" "$PROFILE" "$SUITE" "$OUT")
for ((i=0;i<COUNT;i++)); do
 "$PYTHON_BIN" "$OUT/code/run_memory.py" --manifest "$OUT/manifest.json" --index "$i" --out "$OUT"
done
"$PYTHON_BIN" "$OUT/code/analyze_memory.py" "$OUT"
