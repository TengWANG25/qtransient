"""Finite-horizon voltage bounds for trapezoidal and switched RLC networks.

See docs/accuracy.md for the discrete error dynamics and adjoint recurrence.
These are bounds on errors from inexact linear solves on the same time grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .circuit import Circuit

if TYPE_CHECKING:
    from .emt import _Network


def _positive_voltage(value: float) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError("atol_v must be finite and positive")


@dataclass(frozen=True)
class VoltageTolerance:
    """Request a worst-case solver error budget at one unknown node.

    After the initial solve, at most max_refinements additional residual
    solves are allowed per step. Choose 'raise' to stop on the first missed
    residual limit or 'warn' to keep the trajectory and report all misses.
    """

    node: str
    atol_v: float
    max_refinements: int = 4
    on_failure: str = "warn"

    def __post_init__(self):
        _positive_voltage(self.atol_v)
        if not isinstance(self.max_refinements, Integral) or self.max_refinements < 0:
            raise ValueError("max_refinements must be a nonnegative integer")
        if self.on_failure not in ("warn", "raise"):
            raise ValueError("on_failure must be 'warn' or 'raise'")


@dataclass(frozen=True)
class VoltageGain:
    """Gain from nodal current residuals to one voltage, over len(lag_ohm) steps.

    lag_ohm[k] is the sum of the absolute transfer coefficients for lag k.
    Multiply peak_ohm by a uniform bound on the absolute nodal residual (A)
    to bound the selected node's absolute voltage error (V) in exact arithmetic.
    """

    node: str
    dt: float
    lag_ohm: np.ndarray

    @property
    def peak_ohm(self) -> float:
        return float(np.sum(self.lag_ohm))

    def residual_limit_a(self, atol_v: float) -> float:
        """Uniform per-step current residual limit for this voltage tolerance."""
        _positive_voltage(atol_v)
        return float(atol_v / self.peak_ohm)


@dataclass(frozen=True)
class SwitchedVoltageGain:
    """Energy-based gain for each stored sample on a switched grid.

    step_ohm[k] multiplies the maximum absolute nodal residual through
    sample k. The first entry is zero for the initial state.
    """

    node: str
    step_ohm: np.ndarray

    @property
    def peak_ohm(self) -> float:
        return float(np.max(self.step_ohm))

    def residual_limit_a(self, atol_v: float) -> float:
        _positive_voltage(atol_v)
        return float(atol_v / self.peak_ohm)


@dataclass(frozen=True)
class VoltageReport:
    """Diagnostics for a simulation using VoltageTolerance.

    refinements counts additional solves at each time, including zero at
    t=0. unmet_steps are indices into result.t. A missed sufficient condition
    means the bound did not establish the target for this run.
    """

    target: VoltageTolerance
    gain: VoltageGain | SwitchedVoltageGain
    residual_limit_a: float
    error_bound_v: float
    refinements: np.ndarray
    unmet_steps: np.ndarray

    @property
    def met(self) -> bool:
        return self.unmet_steps.size == 0


def _output_index(net: _Network, node: str) -> int:
    unknown = [net.nodes[i] for i in net.unknown]
    if node not in unknown:
        raise ValueError(f"choose an unknown node for voltage analysis, got {node!r}")
    return unknown.index(node)


def _gain(net: _Network, dt: float, n_steps: int, node: str) -> VoltageGain:
    index = _output_index(net, node)
    lu = splu(net.g_uu.tocsc())
    e = np.zeros(net.unknown.size)
    e[index] = 1
    y = lu.solve(e, trans="T")
    lag = np.zeros(n_steps)
    lag[0] = np.linalg.norm(y, 1)
    dynamic = net.is_l | net.is_c
    if n_steps > 1 and np.any(dynamic):
        # Branch incidence with the known nodes and ground eliminated.
        a, c = net.br_a[dynamic], net.br_c[dynamic]
        j = np.arange(a.size)
        ones = np.ones(a.size)
        inc = sp.csr_matrix((np.r_[ones, -ones], (np.r_[a, c], np.r_[j, j])),
                            shape=(len(net.nodes) + 1, a.size))[net.unknown]
        inc_t = inc.T.tocsr()
        sign = np.where(net.is_l[dynamic], 1., -1.)
        twice_g = 2 * net.br_g[dynamic]
        # The adjoint uses the same symmetric winding blocks as the solve.
        coupled = None if net.br_matrix is None else 2 * net.br_matrix[dynamic][:, dynamic]
        z = -(inc_t @ y)
        for k in range(1, n_steps):
            w = sign * z
            drive = twice_g * w if coupled is None else coupled @ w
            y = lu.solve(inc @ drive, trans="T")
            lag[k] = np.linalg.norm(y, 1)
            z = w - inc_t @ y
    peak = np.sum(lag)
    if not np.isfinite(peak) or peak <= 0:
        raise ArithmeticError("voltage gain is not finite and positive")
    lag.flags.writeable = False
    return VoltageGain(node, dt, lag)


def voltage_gain(circuit: Circuit, dt: float, t_end: float, node: str) -> VoltageGain:
    """Predict a finite-horizon solver error bound without sampling any sources.

    A sparse LU factorization and up to one transpose solve per lag are
    required. This is a classical diagnostic for a fixed network.
    """
    from .emt import _compile, _time_grid

    dt, n_steps = _time_grid(dt, t_end)
    return _gain(_compile(circuit, dt), dt, n_steps, node)
