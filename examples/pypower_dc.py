"""DC power flow of PYPOWER, also with SciPy 2.0.

SciPy 2.0 returns the solution of a linear system in the shape of its right-hand side.
PYPOWER 5.1.21 gives it a column and expects a flat vector, so its DC power flow stops with
an error. The function here flattens the solution and leaves all the rest to PYPOWER.
"""

from __future__ import annotations

import numpy as np
import pypower.dcpf as dcpf
from pypower import api as pp


def rundcpf(case, options):
    """The same as pypower.api.rundcpf."""
    solve = dcpf.pplinsolve
    dcpf.pplinsolve = lambda A, b: np.ravel(solve(A, b))
    try:
        return pp.rundcpf(case, options)
    finally:
        dcpf.pplinsolve = solve
