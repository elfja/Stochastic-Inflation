#!/usr/bin/env python3
"""Run an archived script, with a NumPy import compatibility alias if needed."""
import runpy
import sys
from pathlib import Path
from runtime import prepare_engine

if len(sys.argv) < 2:
    raise SystemExit('Usage: python tools/execute.py SCRIPT [ARGUMENTS ...]')
script = Path(sys.argv[1]).resolve()
prepare_engine(script.parent)
sys.argv = [str(script)] + sys.argv[2:]
runpy.run_path(str(script), run_name='__main__')
