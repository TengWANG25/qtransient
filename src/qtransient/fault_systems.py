"""Three linear solves from one switched electromagnetic transient simulation.

The source and line parameters follow examples/make_linear_systems.py's 230 kV
case. Here a second circuit carries the load when the faulted one opens. All
switching times are prescribed. Only sparse LU advances the trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from numbers import Real

import numpy as np

from .circuit import Circuit
from .linsolve import LUSolver
from .sources import sine
from .switching import SwitchEvent, simulate_switched, switched_voltage_gain
from .systems import LinearSystem, score

_PEAK = 230e3 * sqrt(2 / 3)
_DT = 10e-6
_ON, _CLEAR, _END = 4000, 7850, 12000  # sample numbers, switches act after each sample


@dataclass(frozen=True, eq=False, kw_only=True)
class FaultSystem(LinearSystem):
    """A voltage correction and the original sparse LU step that produced it.

    Entries follow the order of ``nodes``. With the LU history at ``time_s - dt_s``,
    the original system was ``A @ reference_v = rhs_a``. Solving the benchmark
    system gives the change from ``previous_v`` to ``reference_v``. The ``solves``
    field counts the time steps in this phase, including this one.
    """

    phase: str
    time_s: float
    dt_s: float
    fault_ohm: float
    nodes: tuple[str, ...]
    previous_v: np.ndarray
    reference_v: np.ndarray
    rhs_a: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        if len(self.nodes) != self.unknowns or len(set(self.nodes)) != self.unknowns:
            raise ValueError("nodes must identify every unknown exactly once")
        for name in ("previous_v", "reference_v", "rhs_a"):
            value = np.array(getattr(self, name), dtype=float)
            if value.shape != self.b.shape or not np.isfinite(value).all():
                raise ValueError(f"{name} needs one finite value per unknown")
            value.flags.writeable = False
            object.__setattr__(self, name, value)


def _corridor(fault_ohm):
    """One phase of two parallel 100 km lines supplying a resistive load."""
    net = Circuit("230 kV parallel lines")
    net.add_voltage_source("Vs", "grid", "0", sine(_PEAK, 60), r_series=3.8)
    net.add_inductor("Ls", "grid", "send", 0.1)
    net.add_resistor("load", "load", "0", 230**2 / 150)  # 150 MW three-phase at rated voltage
    for line in ("A", "B"):
        middle = f"{line} mid"
        for bus in ("send", "load"):
            end = f"{line} {bus}"
            # Split the 50 km section's 2.5 ohm series resistance across
            # the terminal shunt. Opening the outer part disconnects the
            # terminal while leaving the inductor a path to the capacitor.
            net.add_switch(end, bus, end, on_ohm=1.25)
            net.add_capacitor(f"C {end}", end, "0", 222.5e-9)
            net.add_resistor(f"R {end}", end, f"rl {end}", 1.25)
            net.add_inductor(f"L {end}", f"rl {end}", middle, 64.725e-3)
        net.add_capacitor(f"C {middle}", middle, "0", 445e-9)
    net.add_switch("fault", "A mid", "0", on_ohm=fault_ohm, closed=False)
    events = [SwitchEvent(_ON * _DT, "fault", True)]
    events.extend(SwitchEvent(_CLEAR * _DT, name, False) for name in ("fault", "A send", "A load"))
    return net, events


class _Recorder(LUSolver):
    """Keep only the actual matrix and right-hand side for selected steps."""

    def __init__(self, steps):
        super().__init__()
        self.steps = set(steps)
        self.step = 0
        self.saved = {}

    def prepare(self, A):
        super().prepare(A)
        self.matrix = A.toarray()

    def solve(self, b):
        self.step += 1
        if self.step in self.steps:
            self.saved[self.step] = self.matrix, b.copy()
        return super().solve(b)


def fault_systems(*, fault_ohm: float = 1.0) -> list[FaultSystem]:
    """Return the last pre-fault, first fault-on and first post-fault systems.

    Starting from zero energy, simulate 120 ms with backward Euler at 10 µs.
    A resistive shunt to ground at the midpoint of line A closes just after
    40 ms. It opens along with both ends of the line just after 78.5 ms.

    A uniform current residual within ``limit`` at **every** step is sufficient
    for a voltage error below or equal to 0.1% of phase peak at every node
    on this grid. Passing only these three snapshots cannot certify a run.
    The 14 systems returned by :func:`qtransient.linear_systems` are unchanged.
    """
    try:
        if not isinstance(fault_ohm, Real) or isinstance(fault_ohm, bool):
            raise ValueError
        fault_ohm = float(fault_ohm)
        if not (0 < fault_ohm < float("inf") and isfinite(1 / fault_ohm)):
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError("fault_ohm and its conductance must be positive and finite") from None
    net, events = _corridor(fault_ohm)
    samples = [("pre-fault", _ON, _ON), ("fault-on", _ON + 1, _CLEAR - _ON),
               ("post-fault", _CLEAR + 1, _END - _CLEAR)]
    recorder = _Recorder(step for _, step, _ in samples)
    run = simulate_switched(net, _DT, _END * _DT, events, recorder)
    if np.array_equal(recorder.saved[_ON][0], recorder.saved[_ON + 1][0]):
        raise ValueError("fault_ohm is too large to change the matrix at double precision")
    # The source includes a series resistance, so every node is an unknown.
    peak_gain = max(switched_voltage_gain(net, _DT, _END * _DT, events, node).peak_ohm for node in run.nodes)
    limit = 1e-3 * _PEAK / peak_gain
    systems = []
    label = str(fault_ohm).removesuffix(".0")
    for phase, step, solves in samples:
        A, rhs = recorder.saved[step]
        previous, reference = run.voltages[step - 1:step + 1]
        system = FaultSystem(
            name=f"emt-{label}ohm-{phase}", title=f"230 kV parallel lines, {label} ohm fault, {phase}",
            A=A, b=rhs - A @ previous, limit=limit, unit="A", solves=solves,
            phase=phase, time_s=float(run.t[step]), dt_s=_DT, fault_ohm=fault_ohm, nodes=tuple(run.nodes),
            previous_v=previous, reference_v=reference, rhs_a=rhs,
        )
        if system.imbalance(reference - previous) > limit:
            raise ArithmeticError(f"the LU voltage correction for {system.name} exceeds its residual limit")
        systems.append(system)

    # Same two baselines as examples/make_linear_systems.py. Only a
    # converged result can supply the GMRES count.
    plain = score(lambda A, b: b, systems)
    diagonal = score(lambda A, b: b / np.diag(A), systems)
    for i, rows in enumerate(zip(plain.rows, diagonal.rows)):
        calls = min((row["calls"] for row in rows if row["solved"]), default=None)
        systems[i] = replace(systems[i], gmres=calls)
    return systems
