"""Battery whose open-circuit voltage follows its state of charge.

:meth:`qtransient.Circuit.add_battery` puts a voltage source with a series
resistance into the circuit, and in series with it a resistor and a capacitor in
parallel for each pair of ``rc``. During a run :class:`Running` counts the charge
that leaves and sets the source after every sample.

docs/battery.md has the equations, the checks and the limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

#: How far the state of charge may pass its ends, so that a small swing at the start does not stop a run.
SLACK = 1e-4


@dataclass(frozen=True)
class Battery:
    """Data of one battery."""

    name: str
    volts: Callable  # open-circuit voltage at a state of charge
    low: float  # states of charge between which it is known
    high: float
    coulombs: float
    soc: float
    rise_s: float

    def start(self, stepper, steps: int) -> "Running":
        """The state of this battery for one run."""
        if stepper.steady:  # its voltage has been there for ever
            stepper.preset(f"{self.name}:e", float(self.volts(self.soc)))
        return Running(self, steps, 0.0 if stepper.steady else self.rise_s)


class Running:
    """One battery during a run."""

    SIGNALS = ("soc",)

    def __init__(self, data, steps, rise_s):
        self.data, self.rise_s = data, rise_s
        self.samples = np.zeros((steps + 1, 1))
        self.soc, self.amps, self.slope = data.soc, None, 0.0

    def at_work(self):
        """The network contains the battery already, with its present voltage."""
        return None

    def signals(self):
        """Name and values of the state of charge, one per sample."""
        return [(f"{self.data.name}.soc", self.samples[:, 0].copy())]

    def measure(self, now):
        """Count the charge of the last step with the trapezoidal rule."""
        amps, data = now.i(self.data.name), self.data
        if self.amps is not None:
            self.soc -= now.dt * (self.amps + amps) / 2 / data.coulombs
            self.slope = amps - self.amps
        self.amps = amps
        self.samples[now.step, 0] = self.soc
        if not data.low - SLACK <= self.soc <= data.high + SLACK:
            state = "empty" if self.soc < data.low else "full"
            raise ValueError(
                f"the battery {data.name!r} is {state} at t = {now.t:.12g} s: its state of charge passes "
                f"{data.low if state == 'empty' else data.high:g}. A control can read it with "
                f"now.signal('{data.name}.soc') and stop the current before")

    def act(self, now):
        """Set the source for the next sample. Its current keeps its slope until then."""
        data = self.data
        soc = self.soc - now.dt * (self.amps + self.slope / 2) / data.coulombs
        volts = float(data.volts(min(max(soc, data.low), data.high)))
        there = now.t + now.dt
        now.source(f"{data.name}:e", volts * there / self.rise_s if there < self.rise_s else volts)


def add(circuit, name, plus, minus, *, open_circuit_v, capacity_ah, soc, r_ohm, rc, rise_s) -> None:
    """Add the source, the resistors and the capacitors of a battery. See Circuit.add_battery."""
    from .circuit import Assembly, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    if not all(isinstance(node, str) and node for node in (plus, minus)):
        raise ValueError(f"{name}: node names must be non-empty strings")
    if plus == minus or (is_ground(plus) and is_ground(minus)):
        raise ValueError(f"{name}: both terminals are on the same node")

    def number(label, value, strict=True):
        value = float(value)
        if not math.isfinite(value) or value < 0 or (strict and value == 0):
            raise ValueError(f"{name}: {label} must be finite and {'positive' if strict else 'not negative'}")
        return value

    ohm, hours, rise = number("r_ohm", r_ohm), number("capacity_ah", capacity_ah), number("rise_s", rise_s, False)
    try:
        pairs = [(r, c) for r, c in rc]
    except TypeError:
        raise ValueError(f"{name}: rc needs pairs of a resistance and a capacitance") from None
    pairs = [(number("the resistance of an RC pair", r), number("the capacitance of an RC pair", c)) for r, c in pairs]
    low, high = 0.0, 1.0
    if callable(open_circuit_v):
        volts = open_circuit_v
    elif np.ndim(open_circuit_v) == 0:
        flat = number("open_circuit_v", open_circuit_v)
        volts = lambda soc: flat
    else:
        table = np.array(open_circuit_v, dtype=float)
        if table.ndim != 2 or table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all():
            raise ValueError(f"{name}: open_circuit_v needs pairs of a state of charge and a voltage")
        at, values = table.T
        if not (np.diff(at) > 0).all() or at[0] < 0 or at[-1] > 1:
            raise ValueError(f"{name}: the states of charge in open_circuit_v must rise from pair to pair, "
                             "within 0 and 1")
        low, high = float(at[0]), float(at[-1])
        volts = lambda soc: np.interp(soc, at, values)
    soc = float(soc)
    if not low <= soc <= high:
        raise ValueError(f"{name}: soc must be between {low:g} and {high:g}")
    first = float(volts(soc))
    if not math.isfinite(first) or first <= 0:
        raise ValueError(f"{name}: open_circuit_v must give a positive number of volts, not {first!r}")

    inner = [minus, *(f"{name}:{k}" for k in range(1, len(pairs) + 1))]
    inside = {f"{name}:e", *(f"{name}:{kind}{k}" for k in range(1, len(inner)) for kind in "rc")}
    if circuit._names & {name, *inside}:
        raise ValueError(f"duplicate element name {min(circuit._names & {name, *inside})!r}")
    for k, (r, c) in enumerate(pairs, 1):
        circuit.add_resistor(f"{name}:r{k}", inner[k], inner[k - 1], r)
        circuit.add_capacitor(f"{name}:c{k}", inner[k], inner[k - 1], c)
    circuit.add_voltage_source(f"{name}:e", plus, inner[-1], 0.0, r_series=ohm)
    circuit._names.add(name)
    circuit._models[name] = Assembly(
        f"B {name:<8} {plus} -> {minus}  battery, {hours:g} Ah, {first:g} V at a state of charge of {soc:g}",
        frozenset(inside), frozenset(inside), {name: [(f"{name}:e", 1)]})
    circuit._controlled[name] = Battery(name, volts, low, high, 3600 * hours, soc, rise)
