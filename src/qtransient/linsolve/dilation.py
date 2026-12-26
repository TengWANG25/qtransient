"""Real symmetric dilation of a square linear system."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .._sparse import stack
from .base import LinearSolver
from .classical import LUSolver


class DilationSolver(LinearSolver):
    """Solve A x = b with a backend for symmetric indefinite matrices.

    The augmented system [[0, A], [A.T, 0]] [y, x] = [b, 0] has y = 0
    for invertible A. Its eigenvalues are the signed singular values of A.
    This doubles the order while preserving the 2-norm condition number.
    Both the input and right-hand side must be real. The inner solver
    determines the accuracy of the returned x.
    """

    def __init__(self, solver: LinearSolver):
        if not isinstance(solver, LinearSolver):
            raise TypeError("pass a LinearSolver instance to DilationSolver")
        self.solver = solver
        self.name = f"dilation({solver.name})"
        self._n = None

    @property
    def refine_iters(self):
        return getattr(self.solver, "refine_iters", 0)

    def prepare(self, A) -> None:
        self._n = None
        if not sp.issparse(A):
            A = np.asarray(A)
        if A.ndim != 2 or not A.shape[0] or A.shape[0] != A.shape[1]:
            raise ValueError("expected a nonempty square matrix")
        if np.iscomplexobj(A):
            raise ValueError("dilation requires a real matrix")
        matrix = sp.csr_array(A, dtype=float)
        if not np.isfinite(matrix.data).all():
            raise ValueError("matrix entries must be finite")
        zeros = sp.csr_array(matrix.shape)
        self.solver.prepare(stack([[zeros, matrix], [matrix.T, zeros]]))
        self._n = matrix.shape[0]

    def solve(self, b: np.ndarray) -> np.ndarray:
        n = self._n
        if n is None:
            raise RuntimeError("call prepare(A) before solve(b)")
        if np.iscomplexobj(b):
            raise ValueError("expected a real right-hand side")
        b = np.asarray(b, dtype=float)
        if b.shape != (n,) or not np.isfinite(b).all():
            raise ValueError("right-hand side must be a finite vector matching the matrix")
        result = np.asarray(self.solver.solve(np.r_[b, np.zeros(n)]))
        if result.shape != (2 * n,) or np.iscomplexobj(result) or not np.isfinite(result).all():
            raise ArithmeticError("invalid solution from the wrapped solver")
        return result[n:].copy()

    def info(self) -> dict:
        """Report inner resources and both matrix orders before qubit padding."""
        out = {"name": self.name, "inner_solver": self.solver.name}
        if self._n is not None:
            out = {**self.solver.info(), **out, "matrix_size": self._n, "dilated_size": 2 * self._n}
            if isinstance(self.solver, LUSolver):
                out["factorizations"] = 1
        return out
