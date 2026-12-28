"""Statistical switching: overvoltage statistics over random closing angles.

In a statistical switching study the breaker closes at a random point on the
voltage wave. The simulation is repeated for many closing instants and the
peak overvoltage of each run is collected. The usual summary is the 2% value,
the crest value that has a 2% probability of being exceeded (IEEE Std
1313-1993).

>>> import qtransient as qt
>>> def build(angle_deg):
...     ckt = qt.Circuit("energization")
...     ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=angle_deg))
...     ckt.add_resistor("Rs", "src", "n1", 1.0)
...     ckt.add_inductor("L1", "n1", "n2", 5e-3)
...     ckt.add_capacitor("C1", "n2", "0", 20e-6)
...     return ckt
>>> peaks = qt.closing_angle_peaks(build, range(0, 360, 5), 20e-6, 0.02, nodes=["n2"])
>>> u2 = qt.two_percent_value(peaks)
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

import numpy as np

from .circuit import Circuit
from .emt import simulate
from .result import SimulationResult


def peak_voltage(result: SimulationResult, nodes: Optional[Iterable[str]] = None) -> float:
    """Largest absolute node voltage over time and over ``nodes`` (all nodes if None)."""
    names = list(nodes) if nodes is not None else result.nodes
    return float(max(np.max(np.abs(result.v(n))) for n in names))


def closing_angle_peaks(
    build: Callable[[float], Circuit],
    angles_deg,
    dt: float,
    t_end: float,
    nodes: Optional[Iterable[str]] = None,
    *,
    method: str = "superposition",
    solver="lu",
    start: str = "rest",
    chunk: int = 512,
) -> np.ndarray:
    """Peak overvoltage for each closing angle.

    Parameters
    ----------
    build : callable
        ``build(angle_deg)`` returns the circuit with its switched source
        closing at that point on the wave at t = 0, for example
        ``qt.sine(1.0, 60.0, phase_deg=angle_deg)``.
    angles_deg : array_like
        Closing angles in degrees.
    dt, t_end : float
        Time step and end time, as in :func:`qtransient.simulate`.
    nodes : iterable of str, optional
        Nodes whose voltage counts; all nodes if omitted.
    method : {"superposition", "simulate"}
        ``"simulate"`` runs one EMT simulation per angle and works for any
        circuit. ``"superposition"`` runs only two, at 0 and 90 degrees, and
        uses ``v(phi) = cos(phi) v(0) + sin(phi) v(90)``, because
        ``sin(wt + phi) = cos(phi) sin(wt) + sin(phi) sin(wt + 90 deg)``. That
        is exact only when the network is linear and the switched sine is its
        only source; otherwise use ``"simulate"``.
    solver, start
        Passed to :func:`qtransient.simulate`.
    chunk : int
        Angles combined at a time in superposition mode (bounds memory).

    Returns
    -------
    ndarray
        The peak absolute voltage of each run, in the order of ``angles_deg``.
    """
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float)).ravel()
    if method == "simulate":
        peaks = np.empty(angles.size)
        for i, a in enumerate(angles):
            peaks[i] = peak_voltage(simulate(build(float(a)), dt, t_end, solver=solver, start=start), nodes)
        return peaks
    if method != "superposition":
        raise ValueError(f"method must be 'superposition' or 'simulate', not {method!r}")
    circuit = build(0.0)
    if circuit._controlled or any(el.kind == "D" for el in circuit.elements):
        raise ValueError("superposition needs a linear circuit; use method='simulate' with diodes, inverters, "
                         "batteries, motors, generators or user-defined models")
    r0 = simulate(circuit, dt, t_end, solver=solver, start=start)
    r90 = simulate(build(90.0), dt, t_end, solver=solver, start=start)
    names = list(nodes) if nodes is not None else r0.nodes
    v0 = np.column_stack([r0.v(n) for n in names])  # (time, node)
    v90 = np.column_stack([r90.v(n) for n in names])
    rad = np.radians(angles)
    peaks = np.empty(angles.size)
    for s in range(0, angles.size, max(1, int(chunk))):
        c = np.cos(rad[s : s + chunk])[:, None, None]
        sn = np.sin(rad[s : s + chunk])[:, None, None]
        peaks[s : s + chunk] = np.abs(c * v0[None] + sn * v90[None]).max(axis=(1, 2))
    return peaks


def two_percent_value(peaks, probability: float = 0.02) -> float:
    """The peak exceeded with the given probability: the (1 - probability) quantile."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be between 0 and 1")
    return float(np.quantile(np.asarray(peaks, dtype=float), 1.0 - probability))


def exceedance_probability(peaks, level: float) -> float:
    """Fraction of runs whose peak is above ``level``."""
    return float(np.mean(np.asarray(peaks, dtype=float) > level))
