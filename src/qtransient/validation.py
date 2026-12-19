"""Continuous-time references for the fixed EMT benchmark circuits.

These functions use explicit physical state equations, independent of the
nodal assembly and time integration in qtransient.emt. See docs/validation.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class EMTReference:
    """Output voltage (V) and input inductor current (A) at the requested times."""

    voltage_v: np.ndarray
    current_a: np.ndarray


def _sample(t, matrix, initial, output_index):
    """Evaluate exp(A t) x(0) directly at each time. No EMT history is used."""
    if np.iscomplexobj(t):
        raise ValueError("sample times must be real")
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or not t.size or not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError("supply a nonempty vector of finite nonnegative times in seconds")
    states = np.array([expm(matrix * tk) @ initial for tk in t])
    if not np.all(np.isfinite(states)):
        raise ArithmeticError("nonfinite continuous-time reference")
    return EMTReference(states[:, output_index], states[:, 0])


def series_rlc_reference(t) -> EMTReference:
    """Sample the 1 V step, 1 ohm, 1 mH, 100 uF series RLC case at times t (s).

    Return capacitor voltage at n2 and inductor L current towards n2.
    Both states start at zero. The source reaches 1 V at t=0+.
    """
    r, inductance, c = 1.0, 1e-3, 100e-6
    # States: i_L, v_C, u. The last state holds the step voltage constant.
    a = np.array([
        [-r / inductance, -1 / inductance, 1 / inductance],
        [1 / c, 0, 0],
        [0, 0, 0],
    ])
    return _sample(t, a, np.array([0.0, 0.0, 1.0]), 1)


def line_reference(t) -> EMTReference:
    """Sample the two-section line energized at 1 V peak, 60 Hz at times t (s).

    Return load voltage at n4 and inductor L1 current towards n2. The two
    inductors and two capacitors start at zero stored energy.
    """
    rs, r2, load = 1.0, 2.0, 50.0
    l1 = l2 = 5e-3
    c1 = c2 = 20e-6
    omega = 2 * np.pi * 60
    # States: i_L1, v_C1, i_L2, v_C2, cos(omega t), sin(omega t).
    a = np.array([
        [-rs / l1, -1 / l1, 0, 0, 1 / l1, 0],
        [1 / c1, 0, -1 / c1, 0, 0, 0],
        [0, 1 / l2, -r2 / l2, -1 / l2, 0, 0],
        [0, 0, 1 / c2, -1 / (load * c2), 0, 0],
        [0, 0, 0, 0, 0, -omega],
        [0, 0, 0, 0, omega, 0],
    ])
    return _sample(t, a, np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]), 3)
