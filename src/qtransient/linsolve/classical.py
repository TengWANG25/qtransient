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

    Accept dense or sparse square matrices. Solve one vector or a matrix
    of right-hand sides stored as columns, retaining complex components.
    Both factorization and solves use double precision. A failed prepare
    invalidates the previous factorization.
    """

    name = "lu"

    def __init__(self) -> None:
        self._lu = None
        self._n_solves = 0

    def prepare(self, A) -> None:
        self._lu = None
        self._n_solves = 0
        if not sp.issparse(A):
            A = np.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or not A.shape[0]:
            raise ValueError("expected a nonempty square matrix")
        self._complex = np.iscomplexobj(A)
        matrix = sp.csc_matrix(A, dtype=complex if self._complex else float, copy=True)
        matrix.sum_duplicates()
        if not np.isfinite(matrix.data).all():
            raise ValueError("matrix entries must be finite")
        self._lu = splu(matrix)

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self._lu is None:
            raise RuntimeError("call prepare(A) before solve(b)")
        rhs = np.asarray(b, dtype=complex if np.iscomplexobj(b) else float)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self._lu.shape[0]:
            raise ValueError("right-hand side must have one row per matrix row")
        if not np.isfinite(rhs).all():
            raise ValueError("right-hand side entries must be finite")
        if not self._complex and np.iscomplexobj(rhs):
            # A real LU factor can be reused for the two components.
            x = self._lu.solve(rhs.real) + 1j * self._lu.solve(rhs.imag)
        else:
            x = self._lu.solve(rhs)
        if not np.isfinite(x).all():
            raise ArithmeticError("nonfinite LU solution")
        self._n_solves += 1
        return x

    def info(self) -> dict:
        info = {"name": self.name, "solves": self._n_solves}
        if self._lu is not None:
            info.update(matrix_size=self._lu.shape[0], factorizations=1, **_factor_storage(self._lu))
        return info
