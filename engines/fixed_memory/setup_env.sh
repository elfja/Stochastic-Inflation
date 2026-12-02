#!/bin/bash
# Requires Python 3.10--3.12 (Python 3.11 recommended). No Python 2 fallback.
set -euo pipefail
cd "$(dirname "$0")"
BOOTSTRAP_PYTHON=${BOOTSTRAP_PYTHON:-python3}
"$BOOTSTRAP_PYTHON" -c 'import sys; assert (3,10)<=sys.version_info[:2]<(3,13), "Load Python 3.11 (or set BOOTSTRAP_PYTHON) before running setup_env.sh"'
"$BOOTSTRAP_PYTHON" -m venv .venv
if [[ -n ${WHEELHOUSE:-} ]]; then
    .venv/bin/python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements.txt
else
    .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m pip check
.venv/bin/python tests/validate.py
.venv/bin/python tests/validate_v5.py
.venv/bin/python tests/validate_fpt_analysis.py
.venv/bin/python tests/validate_memory.py
.venv/bin/python -m pip freeze > environment_installed.txt
printf 'Environment ready. Run: source .venv/bin/activate\n'
