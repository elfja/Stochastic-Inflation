#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BOOTSTRAP_PYTHON=${BOOTSTRAP_PYTHON:-python3}
"$BOOTSTRAP_PYTHON" -c 'import sys;assert (3,10)<=sys.version_info[:2]<(3,13), "Use Python 3.10-3.12"'
"$BOOTSTRAP_PYTHON" -m venv .venv
if [[ -n ${WHEELHOUSE:-} ]]; then
 .venv/bin/python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements.txt
else
 .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m pip check
