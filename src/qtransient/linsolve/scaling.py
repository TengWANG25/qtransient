"""Symmetric diagonal equilibration for repeated real linear solves."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import LinearSolver


class DiagonalScaling(LinearSolver):
    """Solve D A D y = D b, then return x = D y.

    The default mode="diagonal" uses D_ii = 1/sqrt(A_ii) and requires a
    positive diagonal. With mode="row_max", D_ii = 1/sqrt(max_j |A_ij|).
    This also works with zero or negative diagonal entries if each row
    has at least one nonzero coefficient. A single congruence step
    preserves positive definiteness but does not guarantee better conditioning
    or lower quantum cost. The inner solver's refinement and condition number
    refer to the scaled system. EMT residuals and the outer adaptive stopping
    test always use the original circuit equations.
    """

    def __init__(self, solver: LinearSolver, *, mode: str = "diagonal"):
        if not isinstance(solver, LinearSolver):
            raise TypeError("pass a LinearSolver instance to DiagonalScaling")
        if isinstance(solver, DiagonalScaling):
            raise ValueError("the solver already uses diagonal scaling")
        if mode not in ("diagonal", "row_max"):
            raise ValueError("mode must be 'diagonal' or 'row_max'")
        self.solver = solver
        self.mode = mode
        self.name = f"{mode}({solver.name})"
        self._d = None

    @property
    def refine_iters(self):
        return getattr(self.solver, "refine_iters", 0)

    @property
    def factors(self) -> np.ndarray:
        """Copy of the diagonal of D for the last successful preparation."""
        if self._d is None:
            raise RuntimeError("call prepare(A) before reading factors")
        return self._d.copy()

    def prepare(self, A) -> None:
        self._d = None
        sparse = sp.issparse(A)
        if not sparse:
            A = np.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise ValueError("expected a nonempty square matrix")
        if np.iscomplexobj(A):
            raise ValueError("expected a real matrix")
        if sparse:
            A = sp.csr_matrix(A, dtype=float, copy=True)
            A.sum_duplicates()  # max must use the assembled entries
        else:
            A = np.asarray(A, dtype=float)
        if not np.isfinite(A.data if sparse else A).all():
            raise ValueError("matrix entries must be finite")
        if self.mode == "diagonal":
            scale = A.diagonal()
            if np.any(scale <= 0):
                raise ValueError("diagonal scaling requires strictly positive diagonal entries")
        else:
            # Only the n row maxima become dense for a sparse n by n matrix.
            scale = (abs(A).max(axis=1).toarray().ravel() if sparse
                     else np.max(np.abs(A), axis=1))
            if np.any(scale == 0):
                raise ValueError("row_max scaling requires a nonzero entry in every row")
        d = 1.0 / np.sqrt(scale)
        if sparse:
            D = sp.diags(d, format="csr")
            B = D @ A @ D
        else:
            B = d[:, None] * A * d[None, :]
        if not np.isfinite(B.data if sparse else B).all():
            raise ArithmeticError("nonfinite scaled matrix")
        self.solver.prepare(B)
        self._d = d

    def solve(self, b: np.ndarray) -> np.ndarray:
        d = self._d
        if d is None:
            raise RuntimeError("call prepare(A) before solve(b)")
        if np.iscomplexobj(b):
            raise ValueError("expected a real right-hand side")
        b = np.asarray(b, dtype=float)
        if b.shape != d.shape or not np.isfinite(b).all():
            raise ValueError("right-hand side must be a finite vector matching the matrix")
        rhs = d * b
        if not np.isfinite(rhs).all():
            raise ArithmeticError("nonfinite scaled right-hand side")
        y = np.asarray(self.solver.solve(rhs))
        if y.shape != b.shape or np.iscomplexobj(y) or not np.isfinite(y).all():
            raise ArithmeticError("invalid solution from the wrapped solver")
        x = d * y
        if not np.isfinite(x).all():
            raise ArithmeticError("nonfinite solution after undoing diagonal scaling")
        return x

    def info(self) -> dict:
        out = dict(self.solver.info()) if self._d is not None else {}
        out.update(name=self.name, inner_solver=self.solver.name, preconditioner=self.mode)
        return out
