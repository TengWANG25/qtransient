"""Linear solver by quantum singular value transformation (QSVT) from NWQLib, noiseless.

NWQLib is a library of quantum algorithms from Pacific Northwest National
Laboratory (https://github.com/pnnl/nwqlib). Its linear solver follows Gilyen
et al., STOC 2019, arXiv:1806.01838. The matrix is the block ``A / ||A||`` of a
unitary gate. The circuit uses this gate ``d`` times, with one rotation in
between, and so applies an odd polynomial ``P`` of degree ``d`` to the
eigenvalues of the block. NWQLib takes the polynomial of lowest degree with

    |k z P(z) - 1| <= tolerance    for 1 / k <= |z| <= 1,

where ``1 / k`` is the smallest absolute eigenvalue of the block. So ``P(z)`` is
close to ``1 / (k z)``. In contrast to HHL there is no clock register, and
``tolerance`` bounds the relative error in every eigenvector. The amplitudes of a
circuit cannot exceed 1, so it applies ``P / s``, where ``s`` is just above the
largest ``|P|``. A run succeeds with the probability ``||P(A / ||A||) b / s||^2``
for a normalized ``b``.

Two evaluation modes give the same result up to the error of the rotation
angles, for which NWQLib allows a tenth of ``tolerance``:

* ``mode="analytic"`` evaluates the polynomial that NWQLib plans at the
  eigenvalues of the matrix.
* ``mode="circuit"`` lets NWQLib simulate its circuit with Qiskit Aer. The
  circuit is linear in ``b``, so it runs once per basis state, and the map is
  reused at every time step.

NWQLib needs Python 3.12 or later. Its interface can still change, so the extra
``nwqlib`` of this package limits the version.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial.chebyshev import chebval

from .._optional import require_nwqlib
from ._encoding import encode_symmetric, pad
from .base import PostSelectedSolver, _real_rhs
from .hhl import MAX_CIRCUIT_QUBITS

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

EXTRA_QUBITS = 3  # in NWQLib's circuit: one for the block and two for the rotations


class QSVTSolver(PostSelectedSolver):
    """QSVT solver of NWQLib for small real symmetric systems of either sign.

    Parameters
    ----------
    tolerance : float
        Largest relative error of the inverse in every eigenvector. The number
        of times that the circuit uses the matrix grows with the condition number
        and with the logarithm of 1 / tolerance.
    mode : {"analytic", "circuit"}
        See the module docstring. Both are noiseless.
    kappa : float, optional
        The polynomial covers the eigenvalues from ``||A||`` down to
        ``||A|| / kappa``. By default it covers all of them. A smaller number
        makes the circuit shorter. Eigenvalues below the range then get too small
        an inverse, so the solution needs more corrections. This works only in
        analytic mode, because NWQLib builds no circuit that leaves eigenvalues out.
    refine_iters, refine_tol, max_qubits
        See :class:`~qtransient.linsolve.base.QuantumLinearSolver`.
    """

    name = "qsvt"
    _encode_matrix = staticmethod(encode_symmetric)

    def __init__(self, tolerance: float = 0.01, mode: str = "analytic", refine_iters: int = 0,
                 refine_tol: float = 1e-12, max_qubits: int = 5, kappa: float | None = None) -> None:
        super().__init__(refine_iters=refine_iters, refine_tol=refine_tol, max_qubits=max_qubits)
        if not 0.0 < float(tolerance) < 1.0:
            raise ValueError("tolerance must be between 0 and 1")
        if mode not in ("analytic", "circuit"):
            raise ValueError("mode must be 'analytic' or 'circuit'")
        if kappa is not None and not 1.0 <= float(kappa) < float("inf"):
            raise ValueError("kappa must be at least 1")
        if kappa is not None and mode == "circuit":
            raise ValueError("kappa needs mode='analytic'")
        require_nwqlib()
        self.tolerance = float(tolerance)
        self.mode = mode
        self.kappa = None if kappa is None else float(kappa)
        self._made = None

    # ----------------------------------------------------------------- prepare
    def _clear_preparation(self) -> None:
        super()._clear_preparation()
        self._made = None

    def _plan(self, A, b, **options):
        """What NWQLib plans for a matrix and one normalized right-hand side."""
        from nwqlib import LinearSystem, plan
        from nwqlib.algorithms.qls import QLS

        method = QLS(epsilon_inv=self.tolerance, block_encoding="dense_dilation")
        return plan(LinearSystem(A=A, b=b), method=method, seed=0, **options)

    def _prepare_encoding(self) -> None:
        enc = self.encoding
        qubits = enc.num_qubits + EXTRA_QUBITS
        if self.mode == "circuit" and qubits > MAX_CIRCUIT_QUBITS:
            raise ValueError(f"circuit mode simulates {qubits} qubits; the limit is {MAX_CIRCUIT_QUBITS}. "
                             "Use mode='analytic'.")
        # The polynomial depends only on the smallest eigenvalue that it has to cover.
        A = enc.scaled if self.kappa is None else np.diag([1.0, 1.0 / self.kappa])
        self._made = made = self._plan(A, np.eye(len(A))[0]).reconstruction
        self._coefficients = np.array(made.polynomial.coefficients) / made.polynomial.rescale
        if self.mode == "analytic":
            self._map = (enc.eigvecs * self.inverse_profile(enc.eigvals)) @ enc.eigvecs.T
        else:
            self._map = self._circuit_map()

    def inverse_profile(self, lam) -> np.ndarray:
        """Effective inverse of the ideal circuit, ``P(lam) / s``, for scaled eigenvalues ``lam``."""
        if self._made is None:
            raise RuntimeError("call prepare(A) first")
        return chebval(np.atleast_1d(np.asarray(lam, dtype=float)) / self._made.alpha, self._coefficients)

    @property
    def inverse_gain(self) -> float:
        """``g`` in the success probability ``(g ||A^-1 b||)^2`` of a unit ``b``, up to the polynomial's error.

        With ``kappa`` this holds for a ``b`` in the eigenvectors that the polynomial covers.
        """
        if self._made is None:
            raise RuntimeError("call prepare(A) first")
        made = self._made
        return float(made.alpha / (made.polynomial_kappa * made.polynomial.rescale) * self.encoding.scale)

    @property
    def total_qubits(self) -> int:
        if self._made is None:
            raise RuntimeError("call prepare(A) first")
        return self.encoding.num_qubits + EXTRA_QUBITS

    # ----------------------------------------------------------------- circuit
    def _circuit_map(self) -> np.ndarray:
        from nwqlib import solve

        enc = self.encoding
        columns = [np.asarray(solve(self._plan(enc.scaled, e)).x) for e in np.eye(enc.dim)]
        # NWQLib returns solutions. The gain takes them back to the amplitudes of the branch that succeeds.
        return np.real(columns).T * self.inverse_gain / enc.scale

    def build_circuit(self, b=None) -> QuantumCircuit:
        """Return NWQLib's circuit for the prepared matrix and ``b``, without measurements.

        A run succeeds if all qubits but the last ``system_qubits`` are measured
        as 0. The last ones then hold the solution.
        """
        if self._made is None:
            raise RuntimeError("call prepare(A) first")
        if self.kappa is not None:
            raise ValueError("NWQLib builds no circuit that leaves eigenvalues out, so kappa must be None")
        from nwqlib import Samples, prepare

        b = _real_rhs(np.linspace(1.0, 2.0, self.encoding.n) if b is None else b)
        if b.size != self.encoding.n:
            raise ValueError(f"b has {b.size} entries, matrix has {self.encoding.n} rows")
        if not b.any():
            raise ValueError("b must be nonzero")
        unit = pad(b / np.abs(b).max(), self.encoding.dim)
        prepared = prepare(self._plan(self.encoding.scaled, unit / np.linalg.norm(unit), output=Samples(), shots=1))
        with prepared.run:
            return prepared.circuits[0].remove_final_measurements(inplace=False)

    def resource_counts(self, b=None, optimization_level: int = 1) -> dict:
        """Modeled resources for one circuit in the ``{cx, u}`` basis, like :meth:`HHLSolver.resource_counts`."""
        from qiskit import transpile

        circuit = transpile(self.build_circuit(b), basis_gates=["cx", "u"], optimization_level=optimization_level)
        ops = circuit.count_ops()
        return {"qubits": circuit.num_qubits, "depth": int(circuit.depth()), "cx": int(ops.get("cx", 0)),
                "gates": int(sum(ops.values()))}

    def info(self) -> dict:
        """Report simulated work and modeled ideal post-selection resources, like :meth:`HHLSolver.info`.

        ``matrix_uses`` counts how often one circuit applies the gate that holds the matrix.
        """
        out = super().info()
        out.update(tolerance=self.tolerance, mode=self.mode, statevector_simulations=0,
                   map_source="analytic" if self.mode == "analytic" else "qiskit_statevector")
        if self._made is not None:
            out.update(matrix_uses=self._made.degree, total_qubits=self.total_qubits,
                       modeled_circuit_qubits=self.total_qubits)
            if self.mode == "circuit":
                out["statevector_simulations"] = self.encoding.dim
        return out
