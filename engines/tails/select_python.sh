# Sourced from package scripts.
if [[ -z ${PYTHON_BIN:-} ]]; then
    if [[ -x "$PACKAGE_DIR/.venv/bin/python" ]]; then
        PYTHON_BIN="$PACKAGE_DIR/.venv/bin/python"
    elif [[ -n ${CONDA_PREFIX:-} && -x "$CONDA_PREFIX/bin/python" ]]; then
        PYTHON_BIN="$CONDA_PREFIX/bin/python"
    elif [[ -n ${VIRTUAL_ENV:-} && -x "$VIRTUAL_ENV/bin/python" ]]; then
        PYTHON_BIN="$VIRTUAL_ENV/bin/python"
    else
        echo 'Run bash setup_env.sh or activate the stoch-v4 conda environment first.' >&2
        exit 2
    fi
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
    printf 'PYTHON_BIN is not executable: %s\nActivate stoch-v4 and export PYTHON_BIN="$CONDA_PREFIX/bin/python", or run bash setup_env.sh.\n' "$PYTHON_BIN" >&2
    exit 2
fi
PYTHON_BIN=$("$PYTHON_BIN" -c 'import sys,numpy,scipy,matplotlib; assert sys.version_info >= (3,10); print(sys.executable)')
export PYTHON_BIN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
