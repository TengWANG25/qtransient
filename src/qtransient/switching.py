"""Scheduled switching and resistance changes with backward Euler.

The fixed-topology trapezoidal solver and its voltage bound are separate.
See docs/switching.md for the integration convention and limitations.
"""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import dataclass, field, replace
from numbers import Integral
from typing import Iterable

import numpy as np
from scipy.sparse.linalg import splu

from .accuracy import SwitchedVoltageGain, VoltageReport, VoltageTolerance, _output_index
from .circuit import Circuit
from .emt import _checked_current, _compile, _relative_residual, _solve_step
from .linsolve import LinearSolver, get_solver
from .result import SimulationResult
from .sources import _coincident

__all__ = ["ResistanceEvent", "SwitchEvent", "SwitchedVoltageGain", "simulate_switched",
           "switched_voltage_gain", "synchronous_buck"]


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


@dataclass(frozen=True)
class SwitchEvent:
    """Open or reclose an existing resistor after the sample at time_s.

    False removes the conductance entirely. True restores the last finite
    resistance, including any change made while the switch was open.

    A switch opens at once, even if it carries current. With at_current_zero
    it waits for the next zero of its current from time_s on, like an AC
    breaker. Only :func:`qtransient.simulate` can find this zero. It warns
    if none comes before the end of the run.
    """

    time_s: float
    resistor: str
    closed: bool
    at_current_zero: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.resistor, str) or not self.resistor:
            raise ValueError("resistor must be a nonempty element name")
        if not math.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("event time must be finite and nonnegative")
        for name in ("closed", "at_current_zero"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        if self.closed and self.at_current_zero:
            raise ValueError("only a switch that opens can wait for a current zero")


def _grid_time(t, dt):
    index = round(t / dt)
    # Preserve the original grid tolerance for cycle * period roundoff.
    if math.isclose(index * dt, t, rel_tol=1e-12, abs_tol=dt * 1e-12):
        return index * dt
    return None


def _schedule(circuit, events, dt, t_end, align_events):
    dt, end = float(dt), float(t_end)
    if not (math.isfinite(dt) and math.isfinite(end) and dt > 0 and end > 0):
        raise ValueError("dt and t_end must be positive and finite")
    if not isinstance(align_events, bool):
        raise TypeError("align_events must be a bool")
    snapped = _grid_time(end, dt)
    if snapped is None and not align_events:
        raise ValueError("t_end must be on the simulation grid")
    if snapped == 0:
        raise ValueError("t_end is too close to zero")
    end = snapped if snapped is not None else end
    regular = round(end / dt) if snapped is not None else math.floor(end / dt)
    resistors = {el.name for el in circuit.elements if el.kind == "R"}
    changes = {0.: {}}
    inserted = {end} if snapped is None else set()
    pending = []
    for e in events:
        if not isinstance(e, (ResistanceEvent, SwitchEvent)):
            raise TypeError("expected a ResistanceEvent or SwitchEvent")
        if e.resistor not in resistors:
            raise ValueError(f"{e.resistor!r} must name an existing resistor")
        if isinstance(e, SwitchEvent) and e.at_current_zero:
            raise ValueError("at_current_zero needs qtransient.simulate, because simulate_switched has to know every "
                             "switching time beforehand")
        at = _grid_time(e.time_s, dt)
        if at is None:
            if not align_events:
                raise ValueError(f"time {e.time_s:g} s is not on the simulation grid")
            at = float(e.time_s)
        if at >= end or _coincident(at, end):
            raise ValueError("events must occur before t_end")
        pending.append((at, e))

    previous = 0.
    for at, e in sorted(pending, key=lambda item: item[0]):
        if _coincident(at, previous):
            at = previous
        elif _grid_time(at, dt) is None:
            inserted.add(at)
        previous = at
        group = changes.setdefault(at, {})
        if e.resistor in group:
            raise ValueError(f"duplicate event for {e.resistor!r} at {at:g} s")
        group[e.resistor] = e

    t = dt * np.arange(regular + 1)
    if inserted:
        t = np.sort(np.concatenate((t, list(inserted))))
    steps = len(t) - 1
    updates = {int(t.searchsorted(at)): group for at, group in changes.items()}
    # Isolate each shortened interval. Regular intervals keep the nominal
    # width, avoiding a solver re-preparation for floating-point noise.
    split = set()
    for at in inserted:
        i = int(t.searchsorted(at))
        split.update([i - 1, i])
    cuts = sorted(set(updates) | split | {i + 1 for i in split if i < steps} | {steps})
    plan = [(i, j, t[i+1] - t[i] if i in split else dt, updates.get(i, {}))
            for i, j in zip(cuts, cuts[1:])]
    return t, plan


def _segments(circuit, t, plan):
    active = copy.copy(circuit)
    opened = set(circuit._open)
    for first, last, h, changes in plan:
        values = {n: float(e.ohms) for n, e in changes.items() if isinstance(e, ResistanceEvent)}
        switches = {n: e.closed for n, e in changes.items() if isinstance(e, SwitchEvent)}
        for name, closed in switches.items():
            if closed:
                opened.discard(name)
            else:
                opened.add(name)
        if values:
            active.elements = [
                replace(el, value=values[el.name]) if el.name in values else el
                for el in active.elements
            ]
        # Trapezoidal stamps at twice the actual width give h/L and C/h.
        try:
            net = _compile(active, 2 * h, open_resistors=frozenset(opened))
        except ValueError as exc:
            raise ValueError(f"at t={t[first]:.12g} s: {exc}") from exc
        if not np.isfinite(net.br_g).all() or not np.isfinite(net.g_uu.data).all():
            raise ArithmeticError(f"nonfinite conductance at step {first}")
        yield first, last, h, net, values, switches


def _energy_gain(circuit, t, plan, node):
    # See docs/switched_accuracy.md. Bound the norm of the energy state
    # across all preceding intervals, including those before a switch.
    gains = np.zeros_like(t)
    accumulated = 0.
    for first, last, h, net, _, _ in _segments(circuit, t, plan):
        index = _output_index(net, node)
        lu = splu(net.g_uu.tocsc())
        selector = np.zeros(net.unknown.size)
        selector[index] = 1.
        z = np.zeros(len(net.nodes) + 1)
        z[net.unknown] = lu.solve(selector, trans="T")
        direct = np.linalg.norm(z, 1)
        dynamic = net.is_l | net.is_c
        if net.br_matrix is None:
            drop = z[net.br_a[dynamic]] - z[net.br_c[dynamic]]
            history_gain = np.sqrt(np.dot(net.br_g[dynamic], drop**2) / h)
            inverse_sum = np.sum(lu.solve(np.ones_like(selector)))
        else:
            drop = z[net.br_a] - z[net.br_c]
            drop[~dynamic] = 0.
            history_gain = np.sqrt(np.dot(drop, net.conduct(drop)) / h)
            # Coupling can make entries of the inverse negative. Bound the
            # quadratic form with absolute entries, streaming one column.
            inverse_sum = 0.
            basis = np.zeros_like(selector)
            for j in range(basis.size):
                basis[j] = 1.
                inverse_sum += np.linalg.norm(lu.solve(basis), 1)
                basis[j] = 0.
        increment = np.sqrt(h * inverse_sum)
        previous = accumulated + increment * np.arange(last - first)
        gains[first + 1:last + 1] = direct + history_gain * previous
        accumulated += increment * (last - first)
    if not np.isfinite(gains).all() or np.any(gains[1:] <= 0):
        raise ArithmeticError("switched voltage gain must be finite and positive")
    gains.flags.writeable = False
    return SwitchedVoltageGain(node, gains)


def switched_voltage_gain(circuit: Circuit, dt: float, t_end: float,
                          events: Iterable[ResistanceEvent | SwitchEvent], node: str, *,
                          align_events: bool = False) -> SwitchedVoltageGain:
    """Predict a conservative voltage gain without evaluating source waveforms."""
    t, plan = _schedule(circuit, events, dt, t_end, align_events)
    return _energy_gain(circuit, t, plan, node)


def simulate_switched(
    circuit: Circuit,
    dt: float,
    t_end: float,
    events: Iterable[ResistanceEvent | SwitchEvent],
    solver: str | LinearSolver = "lu",
    *,
    align_events: bool = False,
    accuracy: VoltageTolerance | None = None,
) -> SimulationResult:
    """Run backward Euler from zero energy with scheduled resistance or switch changes.

    A change after sample k governs the interval to sample k+1. Sources
    use right endpoints. With align_events=True, off-grid events and the
    final time are inserted without shifting the original sample times.
    The circuit is left unchanged. Each segment prepares the given solver.
    The optional bound concerns solver error on this exact integration grid.
    """
    started = time.perf_counter()
    t, plan = _schedule(circuit, events, dt, t_end, align_events)
    steps = len(t) - 1
    lin = get_solver(solver)
    limit = None
    gain_time = 0.
    if accuracy is not None:
        if not isinstance(accuracy, VoltageTolerance):
            raise TypeError("accuracy must be a VoltageTolerance")
        if getattr(lin, "refine_iters", 0):
            raise ValueError("set refine_iters=0 when using adaptive voltage accuracy")
        start = time.perf_counter()
        gain = _energy_gain(circuit, t, plan, accuracy.node)
        limit = gain.residual_limit_a(accuracy.atol_v)
        gain_time = time.perf_counter() - start
        refinements = np.zeros(steps + 1, dtype=int)
    nodes = circuit.nodes
    volts = np.zeros((steps + 1, len(nodes)))
    currents = {el.name: np.zeros(steps + 1) for el in circuit.elements}
    relative = np.zeros(steps + 1)
    imbalance = np.zeros(steps + 1)
    v = np.zeros(len(nodes) + 1)  # Last slot represents ground.
    segments = []
    prepare_time = solve_time = 0.0

    for first, last, h, net, values, switches in _segments(circuit, t, plan):
        if first == 0:
            history = np.zeros(len(net.br_names))
        else:
            # Carry physical states, not the old capacitor history source.
            # C/h changes when an event splits a nominal interval.
            cap = net.is_c
            history[cap] = -net.br_g[cap] * (v[net.br_a[cap]] - v[net.br_c[cap]])
        series = {idx for *_, idx in net.norton}
        passive = [(currents[name], j) for j, name in enumerate(net.br_names) if j not in series]
        start = time.perf_counter()
        # Preserve the original conductances for the independent residual.
        lin.prepare(net.g_uu.copy())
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
            x, residual, extra, elapsed = _solve_step(lin, net.g_uu, b, k, accuracy, limit)
            solve_time += elapsed
            if accuracy is not None:
                refinements[k] = extra
            imbalance[k] = np.max(np.abs(residual))
            relative[k] = _relative_residual(residual, b)
            v[net.unknown] = x
            volts[k] = v[:-1]
            drop = v[net.br_a] - v[net.br_c]
            current = net.conduct(drop) + history
            if not (np.isfinite(current).all() and np.isfinite(imbalance[k])):
                raise ArithmeticError(f"nonfinite branch current or residual at step {k}")
            history[net.is_l] = current[net.is_l]
            history[net.is_c] = -net.br_g[net.is_c] * drop[net.is_c]

            for trace, j in passive:
                trace[k] = current[j]
            for name, *_, j in net.norton:
                currents[name][k] = _checked_current(currents[name][k] - current[j], name, k)
            if net.ideal_v:
                leaving = -inj
                np.add.at(leaving, net.br_a, current)
                np.add.at(leaving, net.br_c, -current)
                for name, index, _ in net.ideal_v:
                    currents[name][k] = _checked_current(leaving[index], name, k)

        segments.append(dict(start_s=t[first], end_s=t[last], step_s=h, changes_ohm=values,
                             switches_closed=switches,
                             solver=copy.deepcopy(lin.info())))

    info = dict(name=segments[0]["solver"]["name"], method="backward_euler",
                segments=segments, prepare_time_s=prepare_time, solve_time_s=solve_time,
                gain_time_s=gain_time)
    for key in ("solves", "quantum_calls", "expected_postselection_attempts",
                "statevector_simulations", "evaluations_total", "not_converged"):
        if any(key in seg["solver"] for seg in segments):
            info[key] = sum(seg["solver"].get(key, 0) for seg in segments)
    if info.get("not_converged", 0):
        warnings.warn(f"{info['not_converged']} inner solves missed tolerance",
                      RuntimeWarning, stacklevel=2)
    report = None
    if accuracy is not None:
        missed = np.flatnonzero(imbalance > limit)
        bound = float(np.max(gain.step_ohm * np.maximum.accumulate(imbalance)))
        report = VoltageReport(accuracy, gain, limit, bound, refinements, missed)
        if not report.met:
            warnings.warn(
                f"voltage target at {accuracy.node!r} unconfirmed: {missed.size} of {steps} "
                f"steps exceeded {limit:.6g} A. Check result.accuracy.unmet_steps.",
                RuntimeWarning, stacklevel=2,
            )
    return SimulationResult(t=t, accuracy=report, nodes=nodes, voltages=volts,
                            currents=circuit._reported(currents),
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
