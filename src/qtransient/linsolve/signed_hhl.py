"""Finite-clock HHL for real symmetric systems of either sign."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from ._encoding import encode_symmetric
from .hhl import HHLSolver, MAX_CIRCUIT_QUBITS


class SignedHHLSolver(HHLSolver):
    """Solve real symmetric nonsingular systems using a signed phase grid.

    With m clock qubits, L = 2**(m-1) - 1 levels represent each sign.
    The zero and half-turn bins have zero amplitude. Scale by the spectral
    radius and rotate by a signed angle. All other settings follow HHLSolver.
    The default five system qubits allow up to 32 unknowns. The analytic
    implementation also limits its clock to 20 bits to bound profile memory.
    """

    name = "signed_hhl"

    def __init__(
        self, clock_qubits: int = 7, mode: str = "analytic", refine_iters: int = 0,
        refine_tol: float = 1e-12, rotation_constant: float | None = None,
        max_qubits: int = 5,
    ) -> None:
        if not isinstance(clock_qubits, Integral) or not 2 <= clock_qubits <= 20:
            raise ValueError("signed clock_qubits must be an integer from 2 to 20")
        super().__init__(clock_qubits, mode, refine_iters, refine_tol, rotation_constant,
                         max_qubits)

    def prepare(self, A) -> None:
        self.encoding = self._map = self._c = None
        self._reset_stats()
        self.encoding = encode_symmetric(A, self.max_qubits)
        try:
            self._prepare_encoding()
        except Exception:
            self.encoding = self._map = self._c = None
            raise

    @property
    def _levels(self) -> int:
        return (1 << (self.clock_qubits - 1)) - 1

    @property
    def evolution_time(self) -> float:
        """Map the endpoints to opposite sides of the half-turn bin."""
        return 2 * np.pi * self._levels / (1 << self.clock_qubits)

    def rotation_amplitudes(self) -> np.ndarray:
        """Signed amplitudes indexed by raw clock values 1 through 2**m - 1."""
        if self._c is None:
            raise RuntimeError("call prepare(A) first")
        pos = np.minimum(1.0, self._c * self._levels / np.arange(1, self._levels + 1))
        return np.r_[pos, 0.0, -pos[::-1]]

    def inverse_profile(self, lam) -> np.ndarray:
        """Sum the Fejer responses in opposite-sign pairs to avoid cancellation."""
        if self._c is None:
            raise RuntimeError("call prepare(A) first")
        lam = np.atleast_1d(np.asarray(lam, dtype=float))
        if lam.ndim != 1 or not np.isfinite(lam).all() or (np.abs(lam) > 1 + 1e-10).any():
            raise ValueError("provide scaled eigenvalues in [-1, 1]")
        levels = self._levels
        size = 1 << self.clock_qubits
        k = np.arange(1, levels + 1, dtype=float)
        weights = np.minimum(1.0, self._c * levels / k)
        angle = np.pi * k / size
        paired = weights * np.sin(2 * angle)
        result = np.empty_like(lam)
        for i, value in enumerate(lam):
            r = abs(value) * levels
            nearest = round(r)
            if r == nearest:
                f = weights[nearest - 1] if nearest else 0.0
            else:
                # P(k | r) - P(-k | r), using the difference of squared
                # sines in the numerator. Subtract k before scaling near a bin.
                u = np.pi * r / size
                roots = np.sin((r - k) * (np.pi / size)) * np.sin(u + angle)
                ratio = (np.sin(np.pi * (r - nearest)) / size) / roots
                f = np.sin(2 * u) * np.sum(paired * ratio**2)
            result[i] = np.copysign(f, value)
        return result

    def build_circuit(self, b=None, flat: bool = False):
        """Build a small signed circuit within the simulator's width limit."""
        if self.total_qubits > MAX_CIRCUIT_QUBITS:
            raise ValueError(f"signed circuit exceeds the limit of {MAX_CIRCUIT_QUBITS} qubits")
        return super().build_circuit(b, flat)

    def info(self) -> dict:
        out = super().info()
        out.update(signed_clock=True, levels_per_sign=self._levels)
        if self.encoding is not None:
            out.update(
                negative_eigenvalues=int(np.sum(self.encoding.eigvals < 0)),
                clock_resolved=self.encoding.kappa <= self._levels * (1 + 1e-12),
                map_bytes=self._map.nbytes,
                statevector_bytes=16 * (1 << self.total_qubits),
                rotations_per_call=2 * self._levels,
            )
        return out
