#!/usr/bin/env bash
# Usage: bash submit_memory.sh smoke|pilot|production A|B|all OUT [--long-memory]
set -euo pipefail
PACKAGE_DIR=$(cd "$(dirname "$0")" && pwd)
source "$PACKAGE_DIR/select_python.sh"
PROFILE=${1:?profile required}; SUITE=${2:?suite required}; OUT=${3:?output required}
OUT=$("$PYTHON_BIN" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$OUT")
shift 3
EXTRA=("$@")
COUNT=$("$PYTHON_BIN" "$PACKAGE_DIR/campaign_memory.py" "$PROFILE" "$SUITE" "$OUT" "${EXTRA[@]}")
mkdir -p "$OUT/logs"
printf '%s cases prepared in %s\n' "$COUNT" "$OUT"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
if [[ -e "$OUT/slurm_submission.json" && ${RESUBMIT:-0} != 1 ]]; then
 echo 'Already submitted. Inspect squeue/sacct; use RESUBMIT=1 only after previous jobs stop. Completed cases are skipped.' >&2; exit 2
fi
export PYTHON_BIN
ARGS=(--parsable --job-name=stoch-memory --array="0-$((COUNT-1))%${MAX_PARALLEL:-8}" --cpus-per-task=1 --mem="${MEMORY:-4G}" --time="${WALLTIME:-48:00:00}" --output="$OUT/logs/%A_%a.out" --error="$OUT/logs/%A_%a.err")
if [[ -n ${PARTITION:-fat} ]]; then ARGS+=(--partition="${PARTITION:-fat}"); fi
if [[ -n ${ACCOUNT:-} ]]; then ARGS+=(--account="$ACCOUNT"); fi
JOB=$(sbatch "${ARGS[@]}" "$OUT/code/memory_worker.sh" "$OUT")
JOB=${JOB%%;*}
AARGS=(--parsable --job-name=stoch-memory-analysis --dependency="afterok:$JOB" --cpus-per-task=1 --mem=8G --time=04:00:00 --output="$OUT/logs/analysis_%j.out" --error="$OUT/logs/analysis_%j.err")
AARGS+=(--partition="${PARTITION:-fat}")
if [[ -n ${ACCOUNT:-} ]]; then AARGS+=(--account="$ACCOUNT"); fi
# Record simulation submission immediately even if analysis submission fails.
"$PYTHON_BIN" -c 'import json,sys,pathlib; pathlib.Path(sys.argv[1]).write_text(json.dumps({"simulation_job":sys.argv[2]}))' "$OUT/slurm_submission.json" "$JOB"
ANALYSIS=$(sbatch "${AARGS[@]}" "$OUT/code/memory_analysis_job.sh" "$OUT")
printf 'Simulation array: %s\nAnalysis after success: %s\n' "$JOB" "$ANALYSIS"
