"""Finite-shot readout of a solution state.

The quantum solvers in this package return the normalized solution ``|x>``
with exact amplitudes. On hardware the amplitudes have to be estimated from
measurements on many copies of ``|x>``. :func:`tomography` simulates that step
with the vector state tomography of Kerenidis and Prakash (Algorithm 4.1 of
arXiv:1808.09266):

1. Measure copies of ``|x>`` in the computational basis. With ``n_i`` counts
   on basis state ``i`` out of ``N``, take ``|x_i| ~ sqrt(p_i)``, ``p_i = n_i / N``.
2. Measure copies of ``(|0>|x> + |1>|p>) / sqrt(2)``, where ``|p>`` holds the
   magnitudes from step 1, after a Hadamard gate on the first qubit. Outcome
   ``(0, i)`` has probability ``(x_i + sqrt(p_i))^2 / 4``, so it is frequent when
   ``x_i > 0`` and rare when ``x_i < 0``. The sign of ``x_i`` is ``+`` when its
   count exceeds ``0.4 p_i N``, else ``-``.

The paper uses ``N = 36 d ln d / delta^2`` copies in each step and proves a
Euclidean error of at most ``sqrt(7) delta`` with probability at least
``1 - 1/d^0.83``. Here the number of copies is a free input, split evenly
between the two steps, and the counts are drawn from the exact multinomial
distributions, so the readout error of any copy budget can be studied.
"""

from __future__ import annotations

import numpy as np

#: sign rule of Algorithm 4.1: positive when n(0, i) > SIGN_THRESHOLD * p_i * N
SIGN_THRESHOLD = 0.4


def tomography(state: np.ndarray, copies: int, rng=None) -> np.ndarray:
    """Estimate a real unit vector from ``copies`` copies of the state ``sum_i x_i |i>``.

    Half of the copies (rounded down, at least one) go to the magnitudes and
    the rest to the sign test. Returns a unit vector with entries
    ``sign_i * sqrt(p_i)``.
    """
    x = np.asarray(state, dtype=float).ravel()
    copies = int(copies)
    if copies < 2:
        raise ValueError("tomography needs at least 2 copies (one per step)")
    nrm = np.linalg.norm(x)
    if nrm == 0.0:
        raise ValueError("state must be nonzero")
    x = x / nrm
    rng = np.random.default_rng(rng)
    n_mag = copies // 2
    n_sign = copies - n_mag
    p = x * x
    p = p / p.sum()
    p_hat = rng.multinomial(n_mag, p) / n_mag
    mag = np.sqrt(p_hat)
    # sign test: outcomes (0, i) and (1, i) with probabilities (x_i +- mag_i)^2 / 4;
    # both vectors have unit norm, so the 2d probabilities sum to 1
    q = np.concatenate([(x + mag) ** 2, (x - mag) ** 2]) / 4.0
    q = np.clip(q, 0.0, None)
    q = q / q.sum()
    n0 = rng.multinomial(n_sign, q)[: x.size]
    sign = np.where(n0 > SIGN_THRESHOLD * p_hat * n_sign, 1.0, -1.0)
    return sign * mag


def tomography_rows(states: np.ndarray, copies: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """:func:`tomography` of many states at once: one unit vector and one number of copies per row."""
    p = states * states
    p /= p.sum(axis=1, keepdims=True)
    n_mag = copies // 2
    n_sign = copies - n_mag
    p_hat = rng.multinomial(n_mag, p) / n_mag[:, None]
    mag = np.sqrt(p_hat)
    q = np.concatenate([(states + mag) ** 2, (states - mag) ** 2], axis=1) / 4.0
    q /= q.sum(axis=1, keepdims=True)
    n0 = rng.multinomial(n_sign, q)[:, : states.shape[1]]
    return np.where(n0 > SIGN_THRESHOLD * p_hat * n_sign[:, None], mag, -mag)


def exact(state: np.ndarray, copies: int = 0, rng=None) -> np.ndarray:
    """Ideal readout: the normalized state itself (the package's earlier behaviour)."""
    x = np.asarray(state, dtype=float).ravel()
    return x / np.linalg.norm(x)
