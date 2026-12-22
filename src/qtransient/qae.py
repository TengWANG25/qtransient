"""Canonical quantum amplitude estimation (QAE), simulated classically.

QAE (Brassard, Hoyer, Mosca and Tapp, 2002) estimates the probability ``a``
that a state-preparation circuit ``A`` produces a "good" outcome. With ``m``
evaluation qubits (``M = 2**m``) it applies the Grover operator
``Q = -A S0 A^dagger S_chi`` under control ``M - 1`` times, runs an inverse
quantum Fourier transform, measures an integer ``y`` and returns
``sin(pi y / M)**2``. With probability at least ``8 / pi**2`` the error is at
most ``2 pi sqrt(a (1 - a)) / M + pi**2 / M**2``, so it shrinks like ``1/M``,
against ``1/sqrt(N)`` for ``N`` classical Monte Carlo samples.

Here ``A`` is a layer of Hadamard gates on an ``n``-qubit index register, so
it prepares the uniform distribution over ``2**n`` cases, and the oracle
``S_chi`` flips the sign of the cases marked in a boolean ``mask``. Two modes:

* ``"analytic"`` uses the exact outcome distribution of the ideal circuit and
  needs only ``a``;
* ``"statevector"`` applies ``Q`` to the state vector of the index register
  ``M - 1`` times and does the inverse Fourier transform with an FFT, which is
  the same ideal circuit computed step by step; it checks the analytic mode.

Neither mode is a speedup: the mask is a table that a classical computer
filled in. A quantum advantage would need the oracle to compute each case
itself as a reversible quantum circuit.
"""

from __future__ import annotations

import numpy as np

BOUND_SUCCESS_PROBABILITY = 8.0 / np.pi**2  # Brassard et al. 2002, Theorem 12


def _fejer(delta: np.ndarray, M: int) -> np.ndarray:
    """sin^2(M pi d) / (M^2 sin^2(pi d)), equal to 1 where d is an integer."""
    d = delta - np.round(delta)
    out = np.ones_like(d)
    nz = np.abs(d) > 1e-15
    out[nz] = np.sin(M * np.pi * d[nz]) ** 2 / (M**2 * np.sin(np.pi * d[nz]) ** 2)
    return out


def qae_estimates(eval_qubits: int) -> np.ndarray:
    """The estimate ``sin(pi y / M)**2`` that each outcome ``y = 0 .. M-1`` stands for."""
    M = 2 ** int(eval_qubits)
    return np.sin(np.pi * np.arange(M) / M) ** 2


def qae_probabilities(eval_qubits: int, a: float | None = None, *, mask=None, mode: str = "analytic") -> np.ndarray:
    """Outcome distribution ``P(y)``, ``y = 0 .. M-1``, of ideal canonical QAE.

    Give the probability ``a`` (analytic mode only) or a boolean ``mask`` of
    length ``2**n`` that marks the good cases among ``2**n`` equally likely ones.
    """
    m = int(eval_qubits)
    if m < 1:
        raise ValueError("eval_qubits must be >= 1")
    M = 2**m
    if mode == "analytic":
        if a is None:
            if mask is None:
                raise ValueError("give a or mask")
            a = float(np.mean(np.asarray(mask, dtype=bool)))
        if not 0.0 <= a <= 1.0:
            raise ValueError("a must be a probability")
        w = np.arcsin(np.sqrt(a)) / np.pi  # eigenphases of Q are +-w (in turns)
        y = np.arange(M) / M
        return 0.5 * (_fejer(y - w, M) + _fejer(y + w, M))
    if mode != "statevector":
        raise ValueError(f"mode must be 'analytic' or 'statevector', not {mode!r}")
    if mask is None:
        raise ValueError("statevector mode needs a mask")
    good = np.asarray(mask, dtype=bool).ravel()
    N = good.size
    if N < 2 or N & (N - 1):
        raise ValueError("mask length must be a power of two (2**n cases)")
    psi = np.full(N, 1.0 / np.sqrt(N))  # A|0> with A = H on every index qubit
    vecs = np.empty((M, N), dtype=complex)
    v = psi.astype(complex)
    for x in range(M):  # vecs[x] = Q^x A|0>; evaluation qubit j controls Q^(2^j)
        vecs[x] = v
        w = np.where(good, -v, v)  # S_chi: flip the sign of good cases
        v = 2.0 * psi * (psi @ w) - w  # -A S0 A^dagger = 2|psi><psi| - I
    amp = np.fft.fft(vecs, axis=0) / M  # inverse QFT on the evaluation register
    return np.sum(np.abs(amp) ** 2, axis=1)


def qae_run(eval_qubits: int, a: float | None = None, *, mask=None, runs: int = 1, rng=None, mode: str = "analytic") -> np.ndarray:
    """Estimates of ``a`` from ``runs`` independent QAE executions (one measurement each)."""
    p = qae_probabilities(eval_qubits, a, mask=mask, mode=mode)
    rng = np.random.default_rng(rng)
    y = rng.choice(p.size, size=int(runs), p=p / p.sum())
    return qae_estimates(eval_qubits)[y]


def qae_error_bound(a: float, eval_qubits: int) -> float:
    """Error bound that holds with probability at least ``8/pi**2`` (Brassard et al. 2002, Theorem 12)."""
    M = 2 ** int(eval_qubits)
    return float(2.0 * np.pi * np.sqrt(a * (1.0 - a)) / M + np.pi**2 / M**2)


def qae_cost(eval_qubits: int) -> dict:
    """Calls per QAE execution: ``grover`` uses of ``Q`` and ``state_prep`` uses of ``A`` or its inverse."""
    M = 2 ** int(eval_qubits)
    return {"grover": M - 1, "state_prep": 2 * (M - 1) + 1}
