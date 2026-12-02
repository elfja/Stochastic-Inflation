#!/bin/bash
set -euo pipefail
PACKAGE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$PACKAGE_DIR"
source "$PACKAGE_DIR/select_python.sh"
OUT=${1:-runs/v5_local_smoke_01}
mkdir -p "$OUT"
if [[ ! -f "$OUT/manifest.json" ]]; then "$PYTHON_BIN" campaign_v5.py smoke --output "$OUT/manifest.json"; fi
COUNT=$("$PYTHON_BIN" -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$OUT/manifest.json")
for ((i=0;i<COUNT;i++)); do "$PYTHON_BIN" run.py --manifest "$OUT/manifest.json" --index "$i" --out "$OUT"; done
"$PYTHON_BIN" finish_campaign.py "$OUT"
