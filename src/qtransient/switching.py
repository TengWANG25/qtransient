"""Experimental grid-aligned resistance changes with backward Euler.

The fixed-topology trapezoidal solver and its voltage bound are separate.
See docs/switching.md for the integration convention and limitations.
"""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Iterable

import numpy as np

from .circuit import Circuit
from .emt import _compile, _solve_checked, _time_grid
from .linsolve import LinearSolver, get_solver
from .result import SimulationResult

__all__ = ["ResistanceEvent", "simulate_switched", "synchronous_buck"]


@dataclass(frozen=True)
class ResistanceEvent:
    """Change one existing resistor after the sample at time_s (seconds)."""

    time_s: float
    resistor: str
    ohms: float

    def __post_init__(self):
        if not isinstance(self.resistor, str) or not self.resistor:
            raise ValueError("resistor must be a nonempty element name")
        if not math.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("event time must be finite and nonnegative")
        if not math.isfinite(self.ohms) or self.ohms <= 0 or not math.isfinite(1.0 / self.ohms):
            raise ValueError("switch resistance and conductance must be positive and finite")


def _boundary(t, dt):
    index = round(t / dt)
    # Allow ordinary floating-point roundoff from e.g. cycle * period.
    if not math.isclose(index * dt, t, rel_tol=1e-12, abs_tol=dt * 1e-12):
        raise ValueError(f"time {t:g} s is not on the simulation grid")
    return index


def _schedule(circuit, events, dt, steps):
    resistors = {el.name for el in circuit.elements if el.kind == "R"}
    changes = {0: {}}
    for e in events:
        if not isinstance(e, ResistanceEvent):
            raise TypeError("events must contain ResistanceEvent instances")
        if e.resistor not in resistors:
            raise ValueError(f"{e.resistor!r} must name an existing resistor")
        k = _boundary(e.time_s, dt)
        if k >= steps:
            raise ValueError("events must occur before t_end")
        group = changes.setdefault(k, {})
        if e.resistor in group:
            raise ValueError(f"duplicate event for {e.resistor!r} at step {k}")
        group[e.resistor] = float(e.ohms)
    return changes


def simulate_switched(
    circuit: Circuit,
    dt: float,
    t_end: float,
    events: Iterable[ResistanceEvent],
    solver: str | LinearSolver = "lu",
) -> SimulationResult:
    """Run backward Euler with grid-aligned finite-resistance changes.

    Start with zero energy. At a boundary k*dt the returned sample k uses
    the previous resistance. Changes at the boundary govern integration
    to sample k+1. Independent sources are evaluated at each step endpoint.
    Events at zero set the first interval. The circuit is left unchanged.

    A fresh preparation of the supplied solver is made per interval of
    constant resistance. Inspect result.solver["segments"] for individual
    statistics. This experimental integrator supplies no voltage bound.
    """
    started = time.perf_counter()
    dt, steps = _time_grid(dt, t_end)
    _boundary(float(t_end), dt)
    changes = _schedule(circuit, events, dt, steps)
    boundaries = sorted(changes) + [steps]
    lin = get_solver(solver)
    active = copy.copy(circuit)
    nodes = circuit.nodes
    t = dt * np.arange(steps + 1)
    volts = np.zeros((steps + 1, len(nodes)))
    currents = {el.name: np.zeros(steps + 1) for el in circuit.elements}
    relative = np.zeros(steps + 1)
    imbalance = np.zeros(steps + 1)
    v = np.zeros(len(nodes) + 1)  # Last slot represents ground.
    history = None
    segments = []
    prepare_time = solve_time = 0.0

    for first, last in zip(boundaries, boundaries[1:]):
        group = changes[first]
        active.elements = [
            replace(el, value=group[el.name]) if el.name in group else el
            for el in active.elements
        ]
        # The existing trapezoidal stamps at 2*dt equal the backward Euler
        # conductances dt/L and C/dt. The actual time grid remains dt.
        net = _compile(active, 2 * dt)
        if not np.isfinite(net.br_g).all() or not np.isfinite(net.g_uu.data).all():
            raise ArithmeticError(f"nonfinite conductance at step {first}")
        if history is None:
            history = np.zeros(len(net.br_names))
        # Only R values change. Branch order, C/dt and the stored L currents
        # and capacitor voltages therefore survive each preparation unchanged.
        series = {idx for *_, idx in net.norton}
        passive = [(currents[name], j) for j, name in enumerate(net.br_names) if j not in series]
        start = time.perf_counter()
        lin.prepare(net.g_uu)
        prepare_time += time.perf_counter() - start

        for k in range(first + 1, last + 1):
            inj = np.zeros_like(v)
            for name, a, b, wf in net.isrc:
                value = currents[name][k] = wf(t[k])
                inj[a] -= value
                inj[b] += value
            for name, a, b, wf, r, _ in net.norton:
                value = currents[name][k] = wf(t[k]) / r
                inj[a] += value
                inj[b] -= value
            for _, index, wf in net.ideal_v:
                v[index] = wf(t[k])

            rhs = inj.copy()
            np.add.at(rhs, net.br_a, -history)
            np.add.at(rhs, net.br_c, history)
            b = rhs[net.unknown] - net.g_uk @ v[net.known]
            if not (np.isfinite(inj).all() and np.isfinite(v).all() and np.isfinite(b).all()):
                raise ArithmeticError(f"nonfinite source or history at step {k}")
            start = time.perf_counter()
            x = _solve_checked(lin, b)
            solve_time += time.perf_counter() - start
            residual = net.g_uu @ x - b
            imbalance[k] = np.max(np.abs(residual))
            norm = np.linalg.norm(b)
            relative[k] = np.linalg.norm(residual) / norm if norm else (np.inf if imbalance[k] else 0.0)
            v[net.unknown] = x
            volts[k] = v[:-1]
            drop = v[net.br_a] - v[net.br_c]
            current = net.br_g * drop + history
            if not (np.isfinite(current).all() and np.isfinite(imbalance[k])):
                raise ArithmeticError(f"nonfinite branch current or residual at step {k}")
            history[net.is_l] = current[net.is_l]
            history[net.is_c] = -net.br_g[net.is_c] * drop[net.is_c]

            for trace, j in passive:
                trace[k] = current[j]
            for name, *_, j in net.norton:
                currents[name][k] -= current[j]
            if net.ideal_v:
                leaving = -inj
                np.add.at(leaving, net.br_a, current)
                np.add.at(leaving, net.br_c, -current)
                for name, index, _ in net.ideal_v:
                    currents[name][k] = leaving[index]

        segments.append(dict(start_s=t[first], end_s=t[last], changes_ohm=group,
                             solver=copy.deepcopy(lin.info())))

    info = dict(name=segments[0]["solver"]["name"], method="backward_euler",
                segments=segments, prepare_time_s=prepare_time, solve_time_s=solve_time)
    for key in ("solves", "quantum_calls", "expected_postselection_attempts",
                "statevector_simulations", "evaluations_total", "not_converged"):
        if any(key in seg["solver"] for seg in segments):
            info[key] = sum(seg["solver"].get(key, 0) for seg in segments)
    if info.get("not_converged", 0):
        warnings.warn(f"{info['not_converged']} inner solves missed tolerance",
                      RuntimeWarning, stacklevel=2)
    return SimulationResult(t=t, nodes=nodes, voltages=volts, currents=currents,
                            residual=relative, residual_inf_a=imbalance, solver=info,
                            wall_time=time.perf_counter() - started)


def synchronous_buck(
    *,
    vin: float = 24.0,
    duty: float = 0.4,
    period_s: float = 100e-6,
    cycles: int = 100,
    inductance_h: float = 0.5e-3,
    capacitance_f: float = 50e-6,
    load_ohm: float = 6.0,
    on_ohm: float = 0.04,
    off_ohm: float = 1e6,
) -> tuple[Circuit, list[ResistanceEvent]]:
    """Build a complementary PWM half bridge and LC filter feeding a resistor.

    Return (circuit, events). Run for cycles * period_s with a time step
    dividing both pulse widths. The output node is "out". The finite switch
    resistances allow reverse current. There is no diode or dead time.
    """
    if not isinstance(cycles, Integral) or isinstance(cycles, bool) or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if not (math.isfinite(period_s) and period_s > 0 and 0 < duty < 1):
        raise ValueError("use a finite positive period and 0 < duty < 1")
    if not 0 < on_ohm < off_ohm:
        raise ValueError("require 0 < on_ohm < off_ohm")
    c = Circuit("synchronous buck")
    c.add_voltage_source("Vs", "in", "0", vin)
    c.add_resistor("high", "in", "pole", on_ohm)
    c.add_resistor("low", "pole", "0", off_ohm)
    c.add_inductor("L", "pole", "out", inductance_h)
    c.add_capacitor("C", "out", "0", capacitance_f)
    c.add_resistor("load", "out", "0", load_ohm)
    events = []
    for cycle in range(cycles):
        if cycle:
            events.extend([ResistanceEvent(cycle * period_s, "high", on_ohm),
                           ResistanceEvent(cycle * period_s, "low", off_ohm)])
        turn_off = (cycle + duty) * period_s
        events.extend([ResistanceEvent(turn_off, "high", off_ohm),
                       ResistanceEvent(turn_off, "low", on_ohm)])
    return c, events
