"""Linear solver interface and the shared logic of the quantum solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ._encoding import Encoding, encode_spd, pad, recover_norm


class LinearSolver(ABC):
    """Backend that solves ``A x = b`` for one fixed matrix and many right-hand sides.

    :func:`qtransient.simulate` calls :meth:`prepare` once with the nodal
    matrix and then :meth:`solve` once per time step plus any requested
    adaptive corrections.
    """

    name = "base"

    @abstractmethod
    def prepare(self, A: Any) -> None:
        """Set up for matrix ``A``, a dense array or a sparse one of SciPy. Simulations pass a sparse array."""

    @abstractmethod
    def solve(self, b: np.ndarray) -> np.ndarray:
        """Return ``x`` with ``A x = b`` for the prepared matrix."""

    def info(self) -> dict:
        """Settings and statistics collected since the last :meth:`prepare`."""
        return {"name": self.name}


def _solve_real(solver, rhs, quantity):
    """Keep the original RHS and reject invalid backend results before any cast."""
    result = np.asarray(solver.solve(rhs.copy()))
    if result.shape != rhs.shape or result.dtype.kind not in "fiu":
        raise ArithmeticError(f"invalid or nonfinite {quantity}, expected a real vector")
    # A backend may reuse its output buffer on the next refinement solve.
    result = result.astype(float, copy=True)
    if not np.isfinite(result).all():
        raise ArithmeticError(f"invalid or nonfinite {quantity}")
    return result


def _real_rhs(b) -> np.ndarray:
    """Accept one finite, real vector, including row and column forms."""
    a = np.asarray(b)
    if np.iscomplexobj(a):
        raise ValueError("expected a real right-hand side")
    if a.ndim > 2 or (a.ndim == 2 and 1 not in a.shape):
        raise ValueError("expected a single right-hand side vector")
    values = np.asarray(a, dtype=float).ravel()
    if not np.isfinite(values).all():
        raise ValueError("right-hand side entries must be finite")
    return values


class QuantumLinearSolver(LinearSolver):
    """Common steps of the quantum solvers.

    The matrix is padded to ``2**n`` rows, scaled so its eigenvalues lie in
    ``[1/kappa, 1]``, and encoded once. Each solve then

    1. normalizes ``b`` into the state ``|b>``,
    2. asks the subclass for the normalized solution state ``|x>``,
    3. recovers the norm classically by least squares, ``alpha = argmin ||A (alpha x) - b||``,
    4. optionally repeats steps 1 to 3 on the residual (iterative refinement).

    Readout of ``|x>`` is ideal (exact amplitudes). The sampling cost of
    reading out a full solution vector is not modelled here. For readout from
    a finite number of copies, wrap the solver in
    :class:`qtransient.linsolve.feedback.FeedbackSolver`.
    """

    def __init__(self, refine_iters: int = 0, refine_tol: float = 1e-12, max_qubits: int = 5) -> None:
        if refine_iters < 0:
            raise ValueError("refine_iters must be >= 0")
        if not np.isfinite(float(refine_tol)) or float(refine_tol) < 0:
            raise ValueError("refine_tol must be finite and nonnegative")
        self.refine_iters = int(refine_iters)
        self.refine_tol = float(refine_tol)
        self.max_qubits = int(max_qubits)
        self.encoding: Encoding | None = None
        self._stats: dict[str, list] = {}

    # hooks for subclasses ---------------------------------------------------
    @abstractmethod
    def _prepare_encoding(self) -> None:
        """Build whatever the solver needs from ``self.encoding``."""

    @abstractmethod
    def _solve_state(self, bhat: np.ndarray) -> np.ndarray:
        """Return the unit-norm solution state for the unit-norm ``bhat`` (padded)."""

    def _reset_stats(self) -> None:
        self._stats = {"calls": []}

    # public API --------------------------------------------------------------
    _encode_matrix = staticmethod(encode_spd)

    def _clear_preparation(self) -> None:
        self.encoding = None
        self._reset_stats()

    def prepare(self, A: Any) -> None:
        """Prepare a new system. Failed validation or setup leaves no active system."""
        self._clear_preparation()
        self.encoding = self._encode_matrix(A, self.max_qubits)
        try:
            self._prepare_encoding()
        except Exception:
            self._clear_preparation()
            raise

    def _solve_padded(self, rhs: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(rhs)
        if nrm == 0.0:
            return np.zeros_like(rhs)
        state = self._solve_state(rhs / nrm)
        return recover_norm(matrix, state, rhs)

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.encoding is None:
            raise RuntimeError("call prepare(A) before solve(b)")
        enc = self.encoding
        b = _real_rhs(b)
        if b.size != enc.n:
            raise ValueError(f"b has {b.size} entries, matrix has {enc.n} rows")
        bp = pad(b, enc.dim)
        if not np.any(bp):
            self._stats["calls"].append(0)
            return np.zeros(enc.n)
        # Avoid underflow/overflow when squaring very small/large physical
        # values in both the state norm and the least-squares dot products.
        matrix = enc.matrix
        units = 1.0
        magnitude = float(np.max(np.abs(bp)))
        if not (1e-120 <= magnitude <= 1e120 and 1e-120 <= enc.scale <= 1e120):
            matrix = enc.scaled
            bp /= magnitude
            units = magnitude / enc.scale
            if units == 0 or not np.isfinite(units):
                raise ArithmeticError("solution scale outside the floating-point range")
        x = self._solve_padded(bp, matrix)
        calls = 1
        for _ in range(self.refine_iters):
            r = bp - matrix @ x
            if np.linalg.norm(r) <= self.refine_tol * np.linalg.norm(bp):
                break
            x = x + self._solve_padded(r, matrix)
            calls += 1
        self._stats["calls"].append(calls)
        result = x[: enc.n] * units
        if not np.isfinite(result).all():
            raise ArithmeticError("nonfinite quantum solution")
        return result

    def info(self) -> dict:
        out: dict[str, Any] = {"name": self.name, "refine_iters": self.refine_iters}
        if self.encoding is not None:
            out.update(
                system_qubits=self.encoding.num_qubits,
                matrix_size=self.encoding.n,
                kappa=self.encoding.kappa,
            )
        calls = self._stats.get("calls", [])
        out["quantum_calls"] = int(np.sum(calls)) if calls else 0
        return out


class PostSelectedSolver(QuantumLinearSolver):
    """A solver whose circuit has to succeed, which a measurement tells.

    :meth:`_prepare_encoding` sets ``_map``. It takes the normalized
    right-hand side to the amplitudes of the branch that is kept.
    """

    _map: np.ndarray | None = None

    def _reset_stats(self) -> None:
        super()._reset_stats()
        self._stats["success_probability"] = []

    def _clear_preparation(self) -> None:
        super()._clear_preparation()
        self._map = None

    def _solve_state(self, bhat: np.ndarray) -> np.ndarray:
        amp = self._map @ bhat
        p = float(amp @ amp)
        if not np.isfinite(p) or p <= 0.0 or p > 1.0 + 1e-8:
            raise RuntimeError(f"invalid post-selection probability: {p}")
        self._stats["success_probability"].append(min(p, 1.0))  # roundoff near 1
        return amp / np.sqrt(p)

    def info(self) -> dict:
        """Add the expected number of runs until each logical call succeeds once, the sum of ``1/p_i``."""
        out = super().info()
        probs = self._stats.get("success_probability", [])
        out["expected_postselection_attempts"] = float(sum(1.0 / p for p in probs))
        if probs:
            out["success_probability_mean"] = float(np.mean(probs))
            out["success_probability_min"] = float(np.min(probs))
        return out
