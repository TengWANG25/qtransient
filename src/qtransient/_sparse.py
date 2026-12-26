"""Sparse arrays. SciPy 2.0 deprecates its sparse matrices, and version 1.11 lacks some functions for arrays.

The indices have 32 bits, as in the sparse matrices before. An array made from 64-bit
indices would keep them and need more memory.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def csr(values, rows, columns, shape) -> sp.csr_array:
    """The values at these places. Those at the same place add up."""
    return sp.csr_array((values, (np.asarray(rows, np.int32), np.asarray(columns, np.int32))), shape=shape)


def on_diagonal(values) -> sp.dia_array:
    """Square array with these values on its diagonal."""
    values = np.asarray(values)
    return sp.dia_array((values[None], [0]), shape=(values.size, values.size))


def stack(table) -> sp.csr_array:
    """Put a table of sparse arrays together, given as a list of rows."""
    return sp.csr_array(sp.vstack([sp.hstack(row) for row in table]))
