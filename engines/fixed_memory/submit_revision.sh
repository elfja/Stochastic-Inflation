#!/bin/bash
set -euo pipefail
PROFILE=${1:-smoke}
OUT=${2:-runs/v5_smoke_01}
if [[ $# -ge 2 ]]; then shift 2; else set --; fi
PACKAGE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$PACKAGE_DIR"
source "$PACKAGE_DIR/select_python.sh"
mkdir -p "$OUT/logs"
OUT=$(cd "$OUT" && pwd)
if [[ "$PROFILE" == fpt && ! -f "$OUT/paper_roots.json" ]]; then
    echo 'Use submit_fpt.sh OUT PILOT_ROOT COMPLETION_ROOT for FPT plus Figure2--7.' >&2
    exit 2
fi
if [[ ! -f "$OUT/manifest.json" ]]; then
    "$PYTHON_BIN" campaign_v5.py "$PROFILE" --output "$OUT/manifest.json" "$@"
    mkdir "$OUT/code"
    cp "$PACKAGE_DIR/"*.py "$PACKAGE_DIR/"*.sh "$PACKAGE_DIR/requirements.txt" "$OUT/code/"
    cp -r "$PACKAGE_DIR/reference_figures_v4" "$OUT/code/"
    "$PYTHON_BIN" -m pip freeze > "$OUT/environment_submit.txt"
elif [[ $# -gt 0 ]]; then
    echo 'Existing manifest is immutable. Use a new output directory.' >&2
    exit 2
fi
[[ -f "$OUT/code/run.py" ]] || { echo 'Frozen source missing; use a fresh output directory.' >&2; exit 2; }
COUNT=$("$PYTHON_BIN" -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$OUT/manifest.json")
JOB=$(sbatch --parsable --partition="${PARTITION:-fat}" --time="${WALLTIME:-2-00:00:00}" --mem="${MEMORY:-4G}" --export=ALL --array="0-$((COUNT-1))%${MAX_PARALLEL:-8}" --chdir="$OUT/code" --output="$OUT/logs/sim_%A_%a.out" "$OUT/code/worker.sh" "$OUT")
JOB=${JOB%%;*}
sbatch --dependency="afterok:$JOB" --partition="${PARTITION:-fat}" --time="${ANALYSIS_WALLTIME:-04:00:00}" --mem=8G --export=ALL --chdir="$OUT/code" --output="$OUT/logs/analysis_%j.out" "$OUT/code/analysis_job.sh" "$OUT"
printf 'Simulation array: %s (%s tasks)\nResults: %s\n' "$JOB" "$COUNT" "$OUT"
