"""Matrix encoding shared by the quantum solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Encoding:
    """A real symmetric positive definite matrix prepared for a quantum solver.

    ``matrix`` is the padded matrix in original units. ``scaled`` is
    ``matrix / scale`` with eigenvalues in ``[1/kappa, 1]``. Padding uses the
    largest eigenvalue on the extra diagonal entries, so the condition number
    does not change, and the padded entries of ``b`` are zero.
    """

    n: int
    num_qubits: int
    matrix: np.ndarray
    scaled: np.ndarray
    scale: float
    eigvals: np.ndarray
    eigvecs: np.ndarray

    @property
    def dim(self) -> int:
        return self.matrix.shape[0]

    @property
    def kappa(self) -> float:
        return float(self.eigvals[-1] / self.eigvals[0])


def to_dense(A) -> np.ndarray:
    if sp.issparse(A):
        A = A.toarray()
    return np.asarray(A, dtype=float)


def encode_spd(A, max_qubits: int) -> Encoding:
    # A sparse case may be far too large to materialize, even temporarily.
    if not sp.issparse(A):
        A = np.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("matrix must be square and nonempty")
    n = A.shape[0]
    q = max(1, math.ceil(math.log2(n)))
    if q > max_qubits:
        raise ValueError(
            f"{n} unknowns need {q} system qubits but max_qubits={max_qubits}; "
            "these solvers are simulated classically and are meant for small networks"
        )
    if np.iscomplexobj(A):
        raise ValueError("the quantum solvers need a real symmetric matrix")
    A = to_dense(A)
    if not np.isfinite(A).all():
        raise ValueError("matrix entries must be finite")
    scale_hint = max(1.0, float(np.abs(A).max()))
    if not np.allclose(A, A.T, rtol=1e-10, atol=1e-12 * scale_hint):
        raise ValueError("the quantum solvers need a real symmetric matrix")
    A = 0.5 * (A + A.T)
    w = np.linalg.eigvalsh(A)
    if w[0] <= 0.0:
        raise ValueError(f"matrix must be positive definite (smallest eigenvalue {w[0]:.3e})")
    N = 2**q
    lam_max = float(w[-1])
    padded = np.zeros((N, N))
    padded[:n, :n] = A
    if N > n:
        padded[n:, n:] = lam_max * np.eye(N - n)
    scaled = padded / lam_max
    eigvals, eigvecs = np.linalg.eigh(scaled)
    return Encoding(n, q, padded, scaled, lam_max, eigvals, eigvecs)


def pad(b: np.ndarray, N: int) -> np.ndarray:
    if not np.isfinite(b).all():
        raise ValueError("right-hand side entries must be finite")
    out = np.zeros(N)
    out[: b.size] = b
    return out


def recover_norm(matrix: np.ndarray, state: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Scale ``state`` by the alpha that minimizes ``||matrix @ (alpha * state) - b||``."""
    a_state = matrix @ state
    denom = float(a_state @ a_state)
    if denom == 0.0:
        return np.zeros_like(state)
    return (float(b @ a_state) / denom) * state
