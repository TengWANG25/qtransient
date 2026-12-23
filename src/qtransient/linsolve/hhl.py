"""Harrow-Hassidim-Lloyd (HHL) linear solver, noiseless.

Circuit layout (Harrow, Hassidim and Lloyd, PRL 103, 150502, 2009):

1. prepare ``|b>`` on the system register,
2. quantum phase estimation (QPE) of ``U = exp(i A t0)`` into an ``m``-qubit clock,
3. rotate an ancilla by ``RY(2 arcsin(C / lambda_k))`` for each clock value ``k``,
4. undo the QPE,
5. keep the runs with ancilla = 1 and clock = 0; the system register then
   holds ``|x>`` proportional to ``A^-1 |b>`` up to the QPE error.

With eigenvalues scaled into ``[1/kappa, 1]`` this module uses
``t0 = 2 pi (2^m - 1) / 2^m``, so clock value ``k`` stands for
``lambda_k = k / (2^m - 1)``. The rotation amplitude is
``a_k = min(1, C / lambda_k)``. By default ``C`` is the largest grid value
that does not exceed the smallest eigenvalue, the usual ``C = O(1/kappa)``
choice; it keeps the post-selection probability as high as the grid allows.

Two evaluation modes give the same result:

* ``mode="circuit"`` builds the Qiskit circuit and simulates it with
  ``qiskit.quantum_info.Statevector``. Because the circuit is linear in
  ``|b>``, the post-selected map is computed once per matrix (one simulation
  per basis state) and then reused at every time step.
* ``mode="analytic"`` evaluates the same ideal circuit in closed form. For an
  eigenvalue ``lambda`` the QPE returns clock value ``k`` with probability
  ``P(k | lambda)`` (the Fejer kernel), so the post-selected output is
  ``f(A) |b>`` with ``f(lambda) = sum_k P(k | lambda) a_k``.
  For padded dimension N, evaluating this profile takes O(N 2^m) time
  and O(2^m) temporary space in addition to dense spectral preprocessing.
  No Qiskit statevector is constructed in this mode.

Both modes cache the dense map at preparation. Each subsequent logical
call applies it in O(N^2) time and uses ideal readout.

Qiskit is needed only for ``mode="circuit"``, ``build_circuit`` and
``resource_counts``.
"""

from __future__ import annotations

import math
import warnings
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import expm

from .._optional import require_qiskit
from ._encoding import pad
from .base import QuantumLinearSolver, _real_rhs

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

#: circuit mode simulates every qubit, so keep it small
MAX_CIRCUIT_QUBITS = 14


def fejer_kernel(delta: np.ndarray, N: int) -> np.ndarray:
    """QPE outcome probability ``|(1/N) sum_j exp(2 pi i j delta)|^2``."""
    delta = np.asarray(delta, dtype=float)
    s = np.sin(np.pi * delta)
    num = np.sin(np.pi * N * delta)
    out = np.ones_like(delta)
    mask = np.abs(s) >= 1e-12
    out[mask] = (num[mask] / (N * s[mask])) ** 2
    return out


class HHLSolver(QuantumLinearSolver):
    """HHL solver for small symmetric positive definite systems.

    Parameters
    ----------
    clock_qubits : int
        Size ``m`` of the phase estimation register. Eigenvalues are resolved
        on a grid of ``2^m - 1`` positive levels. When ``2^m - 1 < kappa``,
        the smallest eigenvalue falls below the first level. Increasing
        m need not reduce the error monotonically for any given network.
    mode : {"analytic", "circuit"}
        See the module docstring. Both are noiseless.
    refine_iters : int
        Classical iterative refinement steps, ``x <- x + HHL(b - A x)``. Each
        step costs one more logical HHL call. QEMTP (Zhou, Feng and Zhang, IEEE TPWRS
        36(4), 2021) also reports an iteration-based HHL revision; this is the
        textbook residual correction and does not claim to reproduce theirs.
    refine_tol : float
        Stop refining once ``||b - A x|| <= refine_tol * ||b||``.
    rotation_constant : float, optional
        ``C`` in units of the scaled eigenvalues (0 < C <= 1). The default
        is the largest grid value at or below the smallest eigenvalue.
        Scaled eigenvalues within eight double-precision epsilons of a bin
        count as on the bin. Under-resolved systems use the first positive bin.
    max_qubits : int
        Largest allowed system register (``2^max_qubits`` unknowns).
    """

    name = "hhl"

    def __init__(
        self,
        clock_qubits: int = 6,
        mode: str = "analytic",
        refine_iters: int = 0,
        refine_tol: float = 1e-12,
        rotation_constant: float | None = None,
        max_qubits: int = 5,
    ) -> None:
        super().__init__(refine_iters=refine_iters, refine_tol=refine_tol, max_qubits=max_qubits)
        if not isinstance(clock_qubits, Integral) or isinstance(clock_qubits, bool) or clock_qubits < 1:
            raise ValueError("clock_qubits must be a positive integer")
        if mode not in ("analytic", "circuit"):
            raise ValueError("mode must be 'analytic' or 'circuit'")
        if rotation_constant is not None and not 0.0 < float(rotation_constant) <= 1.0:
            raise ValueError("rotation_constant must be in (0, 1]")
        self.clock_qubits = int(clock_qubits)
        self.mode = mode
        self.rotation_constant = None if rotation_constant is None else float(rotation_constant)
        self._c: float | None = None
        self._map: np.ndarray | None = None

    # ---------------------------------------------------------------- settings
    @property
    def _levels(self) -> int:
        return (1 << self.clock_qubits) - 1

    @property
    def evolution_time(self) -> float:
        """``t0`` such that the largest scaled eigenvalue (1) maps to clock value ``2^m - 1``."""
        Nc = 2**self.clock_qubits
        return 2.0 * np.pi * (Nc - 1) / Nc

    @property
    def total_qubits(self) -> int:
        if self.encoding is None:
            raise RuntimeError("call prepare(A) first")
        return self.encoding.num_qubits + self.clock_qubits + 1

    @property
    def inverse_gain(self) -> float:
        """``g`` in the success probability ``(g ||A^-1 b||)^2`` of a unit ``b``.

        It is the rotation constant times the spectral radius of ``A``. The
        formula leaves out the error of the finite clock register.
        """
        if self.encoding is None or self._c is None:
            raise RuntimeError("call prepare(A) first")
        return float(self._c * self.encoding.scale)

    def _reset_stats(self) -> None:
        super()._reset_stats()
        self._stats["success_probability"] = []

    # ----------------------------------------------------------------- prepare
    def _clear_preparation(self) -> None:
        super()._clear_preparation()
        self._c = self._map = None

    def _prepare_encoding(self) -> None:
        enc = self.encoding
        smallest = float(np.min(np.abs(enc.eigvals)))
        levels = self._levels
        if smallest * levels < 1.0 - 1e-12:
            warnings.warn(
                f"HHL: kappa = {enc.kappa:.3g} exceeds the clock resolution of {levels} positive levels. "
                "Small eigenvalues are under-resolved. Increase clock_qubits.",
                RuntimeWarning,
                stacklevel=3,
            )
        if self.rotation_constant is None:
            # A change of units can shift an exact grid value just below
            # its bin. Eigensolver roundoff scales with the spectral radius
            # (one after normalization), even for small eigenvalues.
            position = smallest * levels
            nearest = round(position)
            if abs(smallest - nearest / levels) <= 8 * np.finfo(float).eps:
                position = nearest
            self._c = max(1, math.floor(position)) / levels
        else:
            self._c = self.rotation_constant
        if self.mode == "analytic":
            f = self.inverse_profile(enc.eigvals)
            self._map = (enc.eigvecs * f) @ enc.eigvecs.T
        else:
            self._map = self._circuit_map()

    def rotation_amplitudes(self) -> np.ndarray:
        """Ancilla amplitude ``a_k = min(1, C / lambda_k)`` for clock values ``k = 1 .. 2^m - 1``."""
        if self._c is None:
            raise RuntimeError("call prepare(A) first")
        Nc = 2**self.clock_qubits
        k = np.arange(1, Nc, dtype=float)
        return np.minimum(1.0, self._c * (Nc - 1) / k)

    def inverse_profile(self, lam) -> np.ndarray:
        """Effective inverse of the ideal circuit: ``f(lambda) = sum_k P(k|lambda) a_k``.

        ``lam`` are scaled eigenvalues in ``(0, 1]``. An exact inverse would
        give ``C / lambda``.
        """
        lam = np.atleast_1d(np.asarray(lam, dtype=float))
        Nc = 2**self.clock_qubits
        k = np.arange(1, Nc, dtype=float)
        amp = self.rotation_amplitudes()
        out = np.empty_like(lam)
        for i, li in enumerate(lam):
            phi = li * (Nc - 1) / Nc
            out[i] = np.sum(fejer_kernel(phi - k / Nc, Nc) * amp)
        return out

    # ----------------------------------------------------------------- circuit
    def _qpe(self) -> QuantumCircuit:
        require_qiskit("Building an HHL circuit")
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import QFTGate, UnitaryGate

        enc = self.encoding
        q, m = enc.num_qubits, self.clock_qubits
        system = list(range(q))
        clock = list(range(q, q + m))
        qc = QuantumCircuit(q + m, name="QPE")
        qc.h(clock)
        for j in range(m):
            U = expm(1j * self.evolution_time * (2**j) * enc.scaled)
            qc.append(UnitaryGate(U, label=f"U^{2**j}").control(1), [clock[j]] + system)
        qc.append(QFTGate(m).inverse(), clock)
        return qc

    def _rotation(self) -> QuantumCircuit:
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import RYGate

        m = self.clock_qubits
        qc = QuantumCircuit(m + 1, name="1/lambda")
        for k, a_k in enumerate(self.rotation_amplitudes(), start=1):
            if a_k == 0:
                continue
            gate = RYGate(2.0 * np.arcsin(a_k)).control(m, ctrl_state=k, annotated=False)
            qc.append(gate, list(range(m)) + [m])
        return qc

    def build_circuit(self, b=None, flat: bool = False) -> QuantumCircuit:
        """Return the HHL circuit for the prepared matrix.

        Registers: ``b`` (system), ``clock``, ``anc``. If ``b`` is given, a
        ``StatePreparation`` of the normalized, padded ``b`` comes first.
        ``flat=True`` inlines the QPE and rotation blocks.
        """
        if self.encoding is None:
            raise RuntimeError("call prepare(A) first")
        require_qiskit("Building an HHL circuit")
        from qiskit import QuantumCircuit, QuantumRegister
        from qiskit.circuit.library import StatePreparation

        enc = self.encoding
        sys_reg = QuantumRegister(enc.num_qubits, "b")
        clk = QuantumRegister(self.clock_qubits, "clock")
        anc = QuantumRegister(1, "anc")
        qc = QuantumCircuit(sys_reg, clk, anc, name="HHL")
        if b is not None:
            b = _real_rhs(b)
            if b.size != enc.n:
                raise ValueError(f"b has {b.size} entries, matrix has {enc.n} rows")
            bp = pad(b, enc.dim)
            magnitude = np.max(np.abs(bp))
            if magnitude and not 1e-120 <= magnitude <= 1e120:
                bp /= magnitude
            nrm = np.linalg.norm(bp)
            if nrm == 0.0:
                raise ValueError("b must be nonzero")
            qc.append(StatePreparation(bp / nrm), sys_reg)
        qpe, rot = self._qpe(), self._rotation()
        sys_clk = list(sys_reg) + list(clk)
        clk_anc = list(clk) + list(anc)
        if flat:
            qc.compose(qpe, qubits=sys_clk, inplace=True)
            qc.compose(rot, qubits=clk_anc, inplace=True)
            qc.compose(qpe.inverse(), qubits=sys_clk, inplace=True)
        else:
            qc.append(qpe.to_gate(label="QPE"), sys_clk)
            qc.append(rot.to_gate(label="1/lambda"), clk_anc)
            qc.append(qpe.inverse().to_gate(label="QPE_dg"), sys_clk)
        return qc

    def _circuit_map(self) -> np.ndarray:
        enc = self.encoding
        q, m, N = enc.num_qubits, self.clock_qubits, enc.dim
        if q + m + 1 > MAX_CIRCUIT_QUBITS:
            raise ValueError(
                f"circuit mode simulates {q + m + 1} qubits; the limit is {MAX_CIRCUIT_QUBITS}. "
                "Use mode='analytic'."
            )
        core = self.build_circuit(b=None, flat=True)
        from qiskit.quantum_info import Statevector

        keep = (1 << (q + m)) + np.arange(N)  # ancilla = 1, clock = 0
        M = np.zeros((N, N), dtype=complex)
        for s in range(N):
            init = np.zeros(2**core.num_qubits, dtype=complex)
            init[s] = 1.0
            M[:, s] = Statevector(init).evolve(core).data[keep]
        if np.abs(M.imag).max() > 1e-8:
            warnings.warn("HHL circuit map has a non-negligible imaginary part", RuntimeWarning, stacklevel=3)
        return M.real

    def resource_counts(self, b=None, optimization_level: int = 1) -> dict:
        """Modeled resources for one circuit transpiled to the ``{cx, u}`` basis.

        Uses a dense right-hand side by default, so state preparation is
        included. Excludes retries, refinement and solution readout.
        Slow for more than about 6 clock qubits.
        """
        if self.encoding is None:
            raise RuntimeError("call prepare(A) first")
        if b is None:
            b = np.linspace(1.0, 2.0, self.encoding.n)
        qc = self.build_circuit(b, flat=True)
        from qiskit import transpile

        tqc = transpile(qc, basis_gates=["cx", "u"], optimization_level=optimization_level)
        ops = tqc.count_ops()
        return {
            "qubits": tqc.num_qubits,
            "depth": int(tqc.depth()),
            "cx": int(ops.get("cx", 0)),
            "gates": int(sum(ops.values())),
        }

    # ------------------------------------------------------------------- solve
    def _solve_state(self, bhat: np.ndarray) -> np.ndarray:
        amp = self._map @ bhat  # amplitudes of the ancilla = 1, clock = 0 branch
        p = float(amp @ amp)
        if not np.isfinite(p) or p <= 0.0 or p > 1.0 + 1e-8:
            raise RuntimeError(f"invalid HHL post-selection probability: {p}")
        self._stats["success_probability"].append(min(p, 1.0))  # roundoff near 1
        return amp / np.sqrt(p)

    def info(self) -> dict:
        """Report simulated work and modeled ideal post-selection resources.

        ``statevector_simulations`` counts Qiskit basis-state evolutions used
        to prepare the cached map. ``modeled_circuit_qubits`` (also exposed as
        ``total_qubits``) describes circuit width in either mode.

        ``expected_postselection_attempts`` sums ``1/p_i`` over logical HHL
        calls since preparation, including refinement. It assumes independent
        trials until one ancilla=1, clock=0 sample per call. It excludes full
        vector readout and does not count actual hardware shots.
        """
        out = super().info()
        out.update(clock_qubits=self.clock_qubits, mode=self.mode)
        out["map_source"] = "analytic" if self.mode == "analytic" else "qiskit_statevector"
        out["statevector_simulations"] = 0
        if self.encoding is not None:
            out["total_qubits"] = self.total_qubits
            out["modeled_circuit_qubits"] = self.total_qubits
            if self.mode == "circuit":
                out["statevector_simulations"] = self.encoding.dim
            out["rotation_constant"] = float(self._c)
        probs = self._stats.get("success_probability", [])
        out["expected_postselection_attempts"] = float(sum(1.0 / p for p in probs))
        if probs:
            out["success_probability_mean"] = float(np.mean(probs))
            out["success_probability_min"] = float(np.min(probs))
        return out
