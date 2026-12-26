"""Symmetric diagonal equilibration for repeated real linear solves."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .._sparse import on_diagonal
from .base import LinearSolver


class DiagonalScaling(LinearSolver):
    """Solve D A D y = D b, then return x = D y, with D_ii = 1 / sqrt(A_ii).

    Wrap a fresh solver instance. A positive diagonal is required. Congruence
    preserves positive definiteness but does not guarantee better conditioning
    or lower quantum cost. The inner solver's refinement and condition number
    refer to the scaled system. EMT residuals and the outer adaptive stopping
    test always use the original circuit equations.
    """

    def __init__(self, solver: LinearSolver):
        if not isinstance(solver, LinearSolver):
            raise TypeError("pass a LinearSolver instance to DiagonalScaling")
        if isinstance(solver, DiagonalScaling):
            raise ValueError("the solver already uses diagonal scaling")
        self.solver = solver
        self.name = f"diagonal({solver.name})"
        self._d = None

    @property
    def refine_iters(self):
        return getattr(self.solver, "refine_iters", 0)

    def prepare(self, A) -> None:
        self._d = None
        sparse = sp.issparse(A)
        if not sparse:
            A = np.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise ValueError("expected a nonempty square matrix")
        if np.iscomplexobj(A):
            raise ValueError("expected a real matrix")
        A = sp.csr_array(A, dtype=float) if sparse else np.asarray(A, dtype=float)
        if not np.isfinite(A.data if sparse else A).all():
            raise ValueError("matrix entries must be finite")
        diagonal = A.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError("diagonal scaling requires strictly positive diagonal entries")
        d = 1.0 / np.sqrt(diagonal)
        if sparse:
            D = on_diagonal(d)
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
        out.update(name=self.name, inner_solver=self.solver.name, preconditioner="diagonal")
        return out
