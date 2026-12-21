"""Sparse block elimination around a smaller, reusable linear solver."""
from __future__ import annotations

from numbers import Integral

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .base import LinearSolver
from .classical import _factor_storage


class SchurSolver(LinearSolver):
    """Eliminate part of a real square system with sparse LU.

    The inner solver handles the Schur complement of the eliminated
    block. Supply a fresh solver and choose 1 <= size < n. By default
    the retained indices are evenly spaced from 0 to n-1, rounded down
    (size 1 keeps index 0). Explicit zero-based indices override size
    and preserve the supplied order.

    The eliminated principal block must be nonsingular. The inner
    solver's own matrix restrictions apply to the reduced system.
    In particular, a nonsymmetric input need not yield a symmetric
    Schur complement. There is no automatic change of solver or partition.
    A poor partition can amplify roundoff even for a well-conditioned
    full matrix. Check residuals in the original equations.
    """

    def __init__(self, solver: LinearSolver, *, size: int = 16, indices=None):
        if not isinstance(solver, LinearSolver):
            raise TypeError("pass a LinearSolver instance to SchurSolver")
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
            raise ValueError("size must be a positive integer")
        self.solver = solver
        self.name = f"schur({solver.name})"
        self.size = int(size)
        self._indices = None
        if indices is not None:
            try:
                indices = tuple(indices)
            except TypeError as exc:
                raise ValueError("indices must be a sequence of integers") from exc
            if not indices or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0
                                  for i in indices):
                raise ValueError("indices must contain nonnegative integers")
            self._indices = tuple(int(i) for i in indices)
            if len(set(self._indices)) != len(indices):
                raise ValueError("indices must be distinct")
            self.size = len(indices)
        self._retained = None

    @property
    def refine_iters(self):
        return getattr(self.solver, "refine_iters", 0)

    @property
    def retained_indices(self) -> np.ndarray:
        """Full-system indices in the order used by the inner solver."""
        if self._retained is None:
            raise RuntimeError("call prepare(A) first")
        return self._retained.copy()

    def prepare(self, A) -> None:
        self._retained = self._factor = self._er = self._re = self._eliminated = None
        if not sp.issparse(A):
            A = np.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or not A.shape[0]:
            raise ValueError("expected a nonempty square matrix")
        if np.iscomplexobj(A):
            raise ValueError("expected a real matrix")
        n = A.shape[0]
        if self.size >= n:
            raise ValueError(f"retained size must be smaller than the matrix dimension {n}")
        if self._indices is None:
            r = np.arange(self.size, dtype=np.intp) * (n - 1) // max(self.size - 1, 1)
        else:
            if max(self._indices) >= n:
                raise ValueError("retained indices outside the matrix")
            r = np.asarray(self._indices, dtype=np.intp)
        mask = np.ones(n, dtype=bool)
        mask[r] = False
        e = np.flatnonzero(mask)

        A = sp.csr_matrix(A, dtype=float, copy=True)
        A.sum_duplicates()
        A.eliminate_zeros()
        if not np.isfinite(A.data).all():
            raise ValueError("matrix entries must be finite")
        try:
            factor = splu(A[e][:, e].tocsc())
        except RuntimeError as exc:
            raise ValueError("cannot factor the eliminated block, check for singularity "
                             "or choose different retained indices") from exc
        er = A[e][:, r].tocsc()
        re = A[r][:, e]
        schur = A[r][:, r].toarray()

        # S = A_RR - A_RE solve(A_EE, A_ER). Stream one column at a
        # time so we never retain a dense eliminated-by-retained map.
        setup_rhs = 0
        if re.nnz:
            column = np.zeros(e.size)
            for j in range(r.size):
                start, stop = er.indptr[j:j+2]
                if start == stop:
                    continue
                column.fill(0)
                column[er.indices[start:stop]] = er.data[start:stop]
                response = factor.solve(column)
                if not np.isfinite(response).all():
                    raise ArithmeticError("nonfinite eliminated block solve during setup")
                schur[:, j] -= re @ response
                setup_rhs += 1
        if not np.isfinite(schur).all():
            raise ArithmeticError("nonfinite Schur complement")
        self.solver.prepare(schur)
        self._factor, self._er, self._re = factor, er, re
        self._eliminated, self._retained = e, r
        self._setup_rhs, self._solve_rhs, self._solves = setup_rhs, 0, 0

    def _interior(self, rhs):
        if not np.any(rhs):
            return np.zeros_like(rhs)
        self._solve_rhs += 1
        u = self._factor.solve(rhs)
        if not np.isfinite(u).all():
            raise ArithmeticError("nonfinite eliminated block solve")
        return u

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self._retained is None:
            raise RuntimeError("call prepare(A) first")
        e, r = self._eliminated, self._retained
        if np.iscomplexobj(b):
            raise ValueError("expected a real right-hand side")
        b = np.asarray(b, dtype=float)
        if b.shape != (e.size + r.size,) or not np.isfinite(b).all():
            raise ValueError("right-hand side must be a finite vector matching the matrix")

        be, reduced = b[e], b[r]
        y = None
        if self._re.nnz:
            y = self._interior(be)
            reduced -= self._re @ y
        if not np.isfinite(reduced).all():
            raise ArithmeticError("nonfinite reduced right-hand side")
        xr = np.asarray(self.solver.solve(reduced))
        if xr.shape != (r.size,) or np.iscomplexobj(xr) or not np.isfinite(xr).all():
            raise ValueError("invalid solution from the wrapped solver")

        # Re-solve the eliminated rows with the actual retained values.
        # When there is no correction, reuse the initial interior solve.
        coupling = self._er @ xr
        x = np.empty_like(b)
        x[r] = xr
        x[e] = y if y is not None and not np.any(coupling) else self._interior(be - coupling)
        if not np.isfinite(x).all():
            raise ArithmeticError("nonfinite solution after back-substitution")
        self._solves += 1
        return x

    def info(self) -> dict:
        """Report reduced solver stats and classical elimination work.

        Matrix size and solves refer to the full system. Condition numbers
        and quantum resources describe the inner solve. setup_rhs and
        solve_rhs count columns solved with the eliminated block's LU.
        factor_bytes counts the data, index and pointer arrays in its L
        and U factors. schur_bytes counts a dense float64 Schur matrix.
        These figures exclude temporary arrays and solver workspaces.
        """
        if self._retained is None:
            return dict(name=self.name, inner_solver=self.solver.name, solves=0)
        out = dict(self.solver.info())
        out.update(
            name=self.name, inner_solver=self.solver.name, solves=self._solves,
            matrix_size=self._retained.size + self._eliminated.size,
            retained_size=self._retained.size, eliminated_size=self._eliminated.size,
            factorizations=1 + out.get("factorizations", 0),
            **_factor_storage(self._factor),
            schur_bytes=self._retained.size**2 * np.dtype(float).itemsize,
            setup_rhs=self._setup_rhs, solve_rhs=self._solve_rhs,
        )
        return out
