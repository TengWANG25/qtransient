"""Variational quantum linear solver (VQLS).

Follows Bravo-Prieto et al., "Variational Quantum Linear Solver", Quantum 7,
1188 (2023), arXiv:1909.05820, with the normalized global cost

    C(theta) = 1 - |<b| A |x(theta)>|^2 / <x(theta)| A^2 |x(theta)>.

The same paper shows ``C >= eps^2 / kappa^2``, where ``eps`` is the trace
distance between ``|x(theta)>`` and the exact solution state. Stopping at
``C <= (tol / kappa)^2`` therefore bounds that distance by ``tol``.

Ansatz: an RY layer, then ``reps`` blocks of (CX chain, RY layer). All
amplitudes are real, which matches the real systems produced by EMT.

Evaluation:

* ``estimator=None`` (default): exact statevector. The cost is computed as
  the squared norm of the part of ``|b>`` orthogonal to ``A|x>``, which keeps
  full precision near the optimum. Gradients are exact, using
  ``d psi / d theta_p = psi(theta + pi e_p) / 2`` for RY gates.
* ``estimator=<Qiskit EstimatorV2>``: the cost is built from the expectation
  values of ``A^2`` and ``A|b><b|A`` measured as Pauli observables, with
  parameter-shift gradients. These observables have up to ``4^n`` Pauli
  terms. The estimator drives the optimizer. A candidate meeting the
  stopping target must also pass an exact statevector cost check.

Readout and final convergence diagnostics refer to the ideal simulated
ansatz state in both modes. They do not certify a noisy device state.

Qiskit is needed only for ``ansatz_circuit`` and for an ``estimator``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

from .._optional import require_qiskit
from .base import QuantumLinearSolver

if TYPE_CHECKING:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp


class _Converged(Exception):
    pass


def _observable(matrix: np.ndarray) -> SparsePauliOp:
    from qiskit.quantum_info import SparsePauliOp

    # A small eigenvalue can make every coefficient of A|b><b|A tiny.
    # Keep all nonzero terms in both parts of the normalized cost.
    return SparsePauliOp.from_operator(matrix, atol=0.0, rtol=0.0)


def _ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]])


def _cx_chain_matrix(q: int) -> np.ndarray:
    """Matrix of CX(0,1), CX(1,2), ..., CX(q-2,q-1) applied in that order (little endian)."""
    N = 2**q
    layer = np.eye(N)
    for c in range(q - 1):
        t = c + 1
        gate = np.zeros((N, N))
        for i in range(N):
            j = i ^ (1 << t) if (i >> c) & 1 else i
            gate[j, i] = 1.0
        layer = gate @ layer
    return layer


class VQLSSolver(QuantumLinearSolver):
    """VQLS for small symmetric positive definite systems.

    Parameters
    ----------
    reps : int
        Number of (CX chain, RY layer) blocks after the first RY layer.
    tol : float
        Target trace distance to the exact solution state; the optimizer
        stops once ``C <= (tol / kappa)^2``.
    maxiter : int
        BFGS iterations per start.
    restarts : int
        Extra random starts when a start does not reach ``tol``.
    warm_start : bool
        Start each solve from the previous optimum. In time-domain
        simulation the right-hand side changes little between steps, so
        this cuts the optimizer work a lot.
    estimator : qiskit EstimatorV2, optional
        Evaluate the optimizer objective and gradient on this estimator.
        Nonfinite estimates or a nonpositive denominator raise ValueError.
    seed : int, optional
        Seed for random starting points.
    refine_iters, refine_tol, max_qubits
        See :class:`~qtransient.linsolve.base.QuantumLinearSolver`.
    """

    name = "vqls"

    def __init__(
        self,
        reps: int = 3,
        tol: float = 1e-6,
        maxiter: int = 200,
        restarts: int = 5,
        warm_start: bool = True,
        estimator=None,
        seed: int | None = None,
        refine_iters: int = 0,
        refine_tol: float = 1e-12,
        max_qubits: int = 5,
    ) -> None:
        super().__init__(refine_iters=refine_iters, refine_tol=refine_tol, max_qubits=max_qubits)
        if int(reps) < 1:
            raise ValueError("reps must be >= 1")
        if not np.isfinite(float(tol)) or float(tol) <= 0.0:
            raise ValueError("tol must be finite and positive")
        if int(restarts) < 0 or int(maxiter) < 0:
            raise ValueError("restarts and maxiter must be nonnegative")
        self.reps = int(reps)
        self.tol = float(tol)
        self.maxiter = int(maxiter)
        self.restarts = int(restarts)
        self.warm_start = bool(warm_start)
        self.estimator = estimator
        self.seed = seed
        self.num_params = 0
        self._theta: np.ndarray | None = None

    def _reset_stats(self) -> None:
        super()._reset_stats()
        self._stats.update(cost=[], estimated_cost=[], evaluations=[], converged=[])

    # ----------------------------------------------------------------- prepare
    def _clear_preparation(self) -> None:
        super()._clear_preparation()
        self.num_params = 0
        self._theta = self._A = self._cx = self._circuit = self._obs_a2 = None

    def _prepare_encoding(self) -> None:
        enc = self.encoding
        q = enc.num_qubits
        self.num_params = q * (self.reps + 1)
        self._A = enc.scaled
        self._target = (self.tol / enc.kappa) ** 2
        self._theta = None
        self._rng = np.random.default_rng(self.seed)
        self._cx = _cx_chain_matrix(q)
        if self.estimator is not None:
            self._circuit = self.ansatz_circuit()
            self._obs_a2 = _observable(self._A.T @ self._A)

    def ansatz_circuit(self) -> QuantumCircuit:
        """The ansatz as a parameterized Qiskit circuit (same structure as the internal simulator)."""
        if self.encoding is None:
            raise RuntimeError("call prepare(A) first")
        require_qiskit("The VQLS ansatz circuit")
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector

        q = self.encoding.num_qubits
        theta = ParameterVector("t", self.num_params)
        qc = QuantumCircuit(q, name="ansatz")
        for j in range(q):
            qc.ry(theta[j], j)
        for r in range(1, self.reps + 1):
            for c in range(q - 1):
                qc.cx(c, c + 1)
            for j in range(q):
                qc.ry(theta[r * q + j], j)
        return qc

    def state(self, theta: np.ndarray) -> np.ndarray:
        """Ansatz statevector for parameters ``theta`` (real, little endian)."""
        if self.encoding is None:
            raise RuntimeError("call prepare(A) first")
        q = self.encoding.num_qubits
        th = np.asarray(theta, dtype=float).reshape(self.reps + 1, q)
        psi = np.zeros(2**q)
        psi[0] = 1.0
        psi = self._ry_layer(th[0]) @ psi
        for r in range(1, self.reps + 1):
            psi = self._ry_layer(th[r]) @ (self._cx @ psi)
        return psi

    @staticmethod
    def _ry_layer(angles: np.ndarray) -> np.ndarray:
        layer = np.array([[1.0]])
        for a in angles[::-1]:  # qubit q-1 is the leftmost Kronecker factor
            layer = np.kron(layer, _ry(a))
        return layer

    # -------------------------------------------------------------------- cost
    def cost(self, theta: np.ndarray, bhat: np.ndarray) -> float:
        """Normalized global cost for a unit right-hand side ``bhat`` (padded, scaled problem)."""
        if self.encoding is None:
            raise RuntimeError("call prepare(A) first")
        return self._cost_grad_statevector(np.asarray(theta, float), bhat, grad=False)[0]

    def _cost_grad_statevector(self, theta, bhat, grad=True):
        A = self._A
        z = A @ self.state(theta)
        zz = float(z @ z)
        bz = float(bhat @ z)
        w = bhat - (bz / zz) * z  # part of b orthogonal to A|x>
        c = float(w @ w)
        if not grad:
            return c, None
        g = np.empty(theta.size)
        coef = -2.0 * bz / zz
        for p in range(theta.size):
            shifted = theta.copy()
            shifted[p] += np.pi
            dz = 0.5 * (A @ self.state(shifted))
            g[p] = coef * float(dz @ w)
        return c, g

    def _cost_grad_estimator(self, theta, obs_b):
        P = theta.size
        shift = 0.5 * np.pi * np.eye(P)
        params = np.vstack([theta, theta + shift, theta - shift])
        pub = (self._circuit, [[self._obs_a2], [obs_b]], params)
        evs = np.asarray(self.estimator.run([pub]).result()[0].data.evs, dtype=float)
        if evs.shape != (2, 2 * P + 1) or not np.isfinite(evs).all():
            raise ValueError("expected two finite estimator values for each parameter setting")
        e1, e2 = evs[0], evs[1]
        E1, E2 = e1[0], e2[0]
        if E1 <= 0:
            raise ValueError("VQLS estimator denominator <A^2> must be positive")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            d1 = 0.5 * (e1[1 : P + 1] - e1[P + 1 :])
            d2 = 0.5 * (e2[1 : P + 1] - e2[P + 1 :])
            ratio = E2 / E1
            grad = (ratio * d1 - d2) / E1
        if not np.isfinite(ratio) or not np.isfinite(grad).all():
            raise ValueError("VQLS estimator produced a nonfinite cost or gradient")
        return float(1.0 - ratio), grad

    # ------------------------------------------------------------------- solve
    def _solve_state(self, bhat: np.ndarray) -> np.ndarray:
        if self.estimator is not None:
            ab = self._A @ bhat
            obs_b = _observable(np.outer(ab, ab))

            def evaluate(th):
                return self._cost_grad_estimator(th, obs_b)

        else:

            def evaluate(th):
                return self._cost_grad_statevector(th, bhat)

        best = {"cost": np.inf, "theta": None}
        n_eval = 0

        def fun(th):
            nonlocal n_eval
            c, g = evaluate(th)
            n_eval += 1
            if c < best["cost"]:
                best["cost"], best["theta"] = c, th.copy()
            # Shot noise can yield E2 >= E1 even far from the optimum.
            # Accept a candidate only after verifying its simulated state.
            if c <= self._target and (self.estimator is None or self.cost(th, bhat) <= self._target):
                best["cost"], best["theta"] = c, th.copy()
                raise _Converged
            return c, g

        starts = [self._theta.copy()] if (self.warm_start and self._theta is not None) else []
        for _ in range(1 + self.restarts):
            theta0 = starts.pop() if starts else self._rng.uniform(-np.pi, np.pi, self.num_params)
            try:
                minimize(fun, theta0, jac=True, method="BFGS", options={"maxiter": self.maxiter, "gtol": 1e-14})
            except _Converged:
                break

        self._theta = best["theta"]
        verified_cost = best["cost"]
        if self.estimator is not None:
            self._stats["estimated_cost"].append(float(best["cost"]))
            verified_cost = self.cost(self._theta, bhat)
        self._stats["cost"].append(float(verified_cost))
        self._stats["evaluations"].append(n_eval)
        self._stats["converged"].append(bool(verified_cost <= self._target))
        psi = self.state(best["theta"])
        return psi / np.linalg.norm(psi)

    def info(self) -> dict:
        """Report ideal-state cost and convergence for each logical call.

        ``estimated_cost_min`` is the smallest estimator objective at a
        returned candidate since preparation. It can be negative under noise.
        ``evaluations_total`` counts optimizer evaluations, excluding the
        separate ideal-state checks. It does not count hardware shots.
        """
        out = super().info()
        out.update(
            reps=self.reps,
            seed=self.seed,
            num_params=self.num_params,
            tol=self.tol,
            estimator=type(self.estimator).__name__ if self.estimator is not None else "statevector",
        )
        if self.encoding is not None:
            out["total_qubits"] = self.encoding.num_qubits
        if self._stats.get("estimated_cost"):
            out["estimated_cost_min"] = float(np.min(self._stats["estimated_cost"]))
        costs = self._stats.get("cost", [])
        if costs:
            out["cost_max"] = float(np.max(costs))
            out["evaluations_mean"] = float(np.mean(self._stats["evaluations"]))
            out["evaluations_total"] = int(np.sum(self._stats["evaluations"]))
            out["not_converged"] = int(len(costs) - np.sum(self._stats["converged"]))
        return out
