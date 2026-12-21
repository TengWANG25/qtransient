"""Classical reference solver."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .base import LinearSolver


def _factor_storage(lu):
    """Count stored L/U entries and CSC array bytes, excluding solver workspace."""
    factors = lu.L, lu.U
    return dict(factor_nnz=sum(f.nnz for f in factors),
                factor_bytes=sum(f.data.nbytes + f.indices.nbytes + f.indptr.nbytes
                                 for f in factors))


class LUSolver(LinearSolver):
    """Sparse LU factorization (SuperLU through SciPy), factorized once.

    This is the reference every quantum result is compared against.
    """

    name = "lu"

    def __init__(self) -> None:
        self._lu = None
        self._n_solves = 0

    def prepare(self, A) -> None:
        self._lu = splu(sp.csc_matrix(A))
        self._n_solves = 0

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self._lu is None:
            raise RuntimeError("call prepare(A) before solve(b)")
        self._n_solves += 1
        return self._lu.solve(np.asarray(b, dtype=float))

    def info(self) -> dict:
        info = {"name": self.name, "solves": self._n_solves}
        if self._lu is not None:
            info.update(matrix_size=self._lu.shape[0], factorizations=1, **_factor_storage(self._lu))
        return info
