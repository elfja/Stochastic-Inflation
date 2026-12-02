"""Import helpers; the archived numerical source files remain byte-for-byte intact."""
import os
import sys
from pathlib import Path

for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_name, '1')


def prepare_engine(directory):
    import numpy as np
    # NumPy 2.3 removed trapz. The archived import eagerly evaluates np.trapz
    # even when trapezoid exists. Restore that alias in memory, not in source.
    if not hasattr(np, 'trapz'):
        np.trapz = np.trapezoid
    path = str(Path(directory).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


def environment():
    import platform
    import numpy
    import scipy
    import matplotlib
    return dict(python=platform.python_version(), numpy=numpy.__version__,
                scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                platform=platform.platform())
