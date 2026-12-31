"""Transformer and feeder between a bus and a load, as elements of a circuit and in the power flow of the start.

:mod:`qtransient.composite_load` and :mod:`qtransient.data_center` put them in front of their loads. The names of the
data are those of :class:`qtransient.CMLD`. All values are in per unit.
"""

from __future__ import annotations

import cmath
import math

from . import transformer
from .motor import LEAK

#: The feeder becomes shorter if the voltage at its end would be lower than this at the start.
LEAST = 0.95
#: Magnetizing current of the transformer in per unit. The data have none, but coupled coils need a little.
MAGNETIZING = 1e-7


def var_per_watt(factor):
    """Reactive over active power. A negative power factor stands for a load that delivers reactive power."""
    return math.tan(math.acos(factor))


def through_the_transformer(data, power, volts):
    """Ratio of the transformer in per unit, and voltage and current behind it. The voltage at the bus has phase 0."""
    amps = (power / volts).conjugate()
    if not data.xxf_pu:
        return 1.0, complex(volts), amps
    amps *= data.tfixhs
    behind, tap, beside = volts / data.tfixhs - 1j * data.xxf_pu * amps, 1.0, data.tfixls - 1
    if data.ltc and data.vmax_pu > data.vmin_pu + 2 * data.step:
        aim, z = (data.vmin_pu + data.vmax_pu) / 2, complex(data.rcmp_pu, data.xcmp_pu)
        low, high = math.ceil((data.tmin - 1) / data.step - 1e-6), math.floor((data.tmax - 1) / data.step + 1e-6)
        tap = min((1 + data.step * k for k in range(low, high + 1)),
                  key=lambda tap: abs(abs(behind * (tap + beside) - z * amps / (tap + beside)) - aim), default=1.0)
    tap += beside
    return tap, behind * tap, amps / tap


def along_the_feeder(data, volts, amps):
    """The share of the feeder that is left, and the voltage at its end.

    It becomes shorter if the voltage at the end would be too low, as the specification asks for.
    """
    fall = complex(data.rfdr_pu, data.xfdr_pu) * amps
    if not fall or abs(volts) <= LEAST:
        return 0.0, volts
    if abs(volts - fall) >= LEAST:
        return 1.0, volts - fall
    along = (volts.conjugate() * fall).real
    part = (along - math.sqrt(max(along ** 2 - abs(fall) ** 2 * (abs(volts) ** 2 - LEAST ** 2), 0.0))) / abs(fall) ** 2
    return part, volts - part * fall


class Feeder:
    """The elements between a bus and the loads of ``name``.

    ``at`` are the nodes that they have reached, ``parts`` all elements and ``currents`` those that carry the current
    from the bus. ``inner`` has the voltages of the nodes behind the bus at the start, over that of their phase at
    the bus. ``va``, ``line_v`` and ``low_v`` are the base power and the voltages between phases on both sides.
    """

    def __init__(self, circuit, name, nodes, *, va, line_v, low_v, w, volts):
        from .circuit import Element

        self.element, self.circuit, self.name, self.bus, self.at = Element, circuit, name, nodes, nodes
        self.va, self.line_v, self.low_v, self.w, self.volts = va, line_v, low_v, w, volts
        self.ohm = low_v ** 2 / va
        self.currents = {f"{name}.{phase}": [] for phase in "abc"}
        taken = {each for each in circuit._names if each.startswith(f"{name}:")} | circuit._names & {
            name, *self.currents}
        if taken:
            raise ValueError(f"duplicate element name {min(taken)!r}")
        self.parts, self.inner = set(), {}
        self.drawn, self.turn = [], 1.0  # what carries the current, and how the transformer changes voltages

    def between(self, kind, first, second, value):
        """Three equal elements. Return their names."""
        out = [f"{self.name}:{kind} {phase}" for phase in "abc"]
        for each, one, other in zip(out, first, second):
            self.circuit._add(self.element(each, kind[0], one, other, value=value))
        self.parts.update(out)
        return out

    def shunt(self, label, susceptance):
        """A capacitor or a coil at each phase, or nothing."""
        if susceptance > 0:
            return self.between(f"C{label}", self.at, "000", susceptance / self.ohm / self.w)
        return self.between(f"L{label}", self.at, "000", -self.ohm / susceptance / self.w) if susceptance else ()

    def expect(self, value):
        self.inner.update((node, value / self.volts * self.turn) for node in self.at)

    def transformer(self, data, group, tap, low):
        """The transformer, if the data have one. ``low`` is the voltage behind it."""
        if not data.xxf_pu:
            return
        name, bus = self.name, self.bus
        # A path to ground behind an open breaker
        leaks = self.between("R bus", bus, "000", LEAK * self.line_v ** 2 / self.va)
        self.at, inside = tuple(f"{name}.low.{phase}" for phase in "abc"), f"{name}:T"
        transformer.add(self.circuit, inside, bus, self.at, group, rated_va=self.va, hv_v=self.line_v * data.tfixhs,
                        lv_v=self.low_v * tap, frequency_hz=self.w / (2 * math.pi), reactance_pu=data.xxf_pu,
                        resistance_pu=0.0, magnetizing_pu=MAGNETIZING, core_loss_pu=0.0, hv_neutral=None,
                        lv_neutral=None)
        built = self.circuit._models.pop(inside)
        self.parts |= built.parts
        self.currents = {f"{name}.{phase}": [*built.currents[f"{inside}.hv.{phase}"], (leak, 1)]
                         for phase, leak in zip("abc", leaks)}
        self.turn = self.low_v / self.line_v * cmath.exp(-1j * math.radians(30 * int(group.lstrip("DYNdyn"))))
        self.expect(low)

    def line(self, data, part, low, end, amps):
        """This part of the feeder, from the voltage ``low`` to ``end``."""
        if not part:
            return
        begin, self.at = self.at, tuple(f"{self.name}.end.{phase}" for phase in "abc")
        ohms, henry = part * data.rfdr_pu * self.ohm, part * data.xfdr_pu * self.ohm / self.w
        middle = tuple(f"{self.name}:{phase}" for phase in "abc") if ohms and henry else self.at
        first = self.between("R", begin, middle, ohms) if ohms else ()
        second = self.between("L", middle if ohms else begin, self.at, henry) if henry else ()
        self.drawn.append(first or second)
        self.expect(end)
        if ohms and henry:
            self.inner.update((node, (low - part * data.rfdr_pu * amps) / self.volts * self.turn) for node in middle)

    def leak(self):
        """A path to ground at the loads."""
        return self.between("R leak", self.at, "000", LEAK * self.ohm)

    def close(self, data, part, *loads):
        """Say what carries the currents from the bus. ``loads`` are the names of what is connected at the end."""
        if not part:
            self.drawn += loads
        if not data.xxf_pu:
            for each in self.drawn:
                for phase, element in zip("abc", each):
                    self.currents[f"{self.name}.{phase}"].append((element, 1))
