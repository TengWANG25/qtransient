"""Simulation results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from .accuracy import VoltageReport
from .circuit import is_ground


@dataclass
class SimulationResult:
    """Time series produced by :func:`qtransient.simulate`.

    Attributes
    ----------
    t : ndarray
        Time points in seconds, starting at 0.
    nodes : list of str
        Non-ground node names, matching the columns of ``voltages``.
    voltages : ndarray, shape (len(t), len(nodes))
        Node voltages to ground.
    currents : dict
        Element name to current waveform. Passive elements: current from
        ``n1`` to ``n2``. Voltage sources: current delivered from the positive
        terminal into the network. Current sources: the source current.
    residual : ndarray
        Relative residual ``||G x - b|| / ||b||`` of the nodal solve at each
        step, checked classically (0 at t = 0). For a zero RHS it is
        infinite if the residual is nonzero and zero otherwise.
    residual_inf_a : ndarray
        Largest absolute nodal current imbalance in amperes at each step.
    accuracy : VoltageReport or None
        Conditional error bound and corrections for a requested tolerance.
    wall_time : float
        Elapsed simulation time in seconds, including setup and gain analysis.
    solver : dict
        Solver name, settings and per-step statistics.
    signals : dict
        Name to waveform of the signals of inverters, machines, batteries and
        models, such as ``"G1.rpm"``, and of the values that a control
        recorded. A recorded value stays until the next one, and it is NaN
        before the first.
    events : list
        Every change of a switch, resistor or diode with its exact time.
    keep : tuple of str or None
        The argument of :func:`qtransient.simulate` that chose these voltages,
        currents and signals. None if the run kept everything.
    """

    t: np.ndarray
    nodes: list[str]
    voltages: np.ndarray
    currents: dict[str, np.ndarray]
    residual: np.ndarray
    solver: dict = field(default_factory=dict)
    wall_time: float = 0.0
    residual_inf_a: np.ndarray = field(default_factory=lambda: np.empty(0))
    accuracy: VoltageReport | None = None
    signals: dict[str, np.ndarray] = field(default_factory=dict)
    events: list = field(default_factory=list)
    keep: tuple | None = None

    def v(self, node: str) -> np.ndarray:
        """Voltage of ``node`` to ground."""
        if is_ground(node):
            return np.zeros_like(self.t)
        try:
            return self.voltages[:, self.nodes.index(node)]
        except ValueError:
            if self.keep is not None:
                raise KeyError(f"this run did not keep the voltage of {node!r}, only those of {self.nodes}") from None
            raise KeyError(f"no node named {node!r}; nodes are {self.nodes}") from None

    def vdiff(self, n1: str, n2: str) -> np.ndarray:
        """Voltage ``v(n1) - v(n2)``."""
        return self.v(n1) - self.v(n2)

    def i(self, element: str) -> np.ndarray:
        """Current of an element (see the class docstring for directions)."""
        try:
            return self.currents[element]
        except KeyError:
            inside = [name for name in self.currents if name.startswith(f"{element}.")]
            if inside:
                raise KeyError(f"{element!r} has several currents: {', '.join(inside)}") from None
            if self.keep is not None:
                raise KeyError(f"this run did not keep the current of {element!r}, only those of "
                               f"{list(self.currents)}") from None
            raise KeyError(f"no element named {element!r}") from None

    def max_error(self, reference: "SimulationResult", nodes: Optional[Iterable[str]] = None) -> float:
        """Largest absolute node-voltage difference to ``reference`` (same time grid)."""
        if self.t.shape != reference.t.shape or not np.allclose(self.t, reference.t, rtol=1e-12, atol=0):
            raise ValueError("results use different time grids")
        names = [nodes] if isinstance(nodes, str) else (list(nodes) if nodes is not None else self.nodes)
        return float(max(np.max(np.abs(self.v(n) - reference.v(n))) for n in names))

    def __repr__(self) -> str:
        return (
            f"SimulationResult(solver={self.solver.get('name')!r}, steps={len(self.t) - 1}, "
            f"nodes={len(self.nodes)}, max_residual={np.max(self.residual):.2e})"
        )
