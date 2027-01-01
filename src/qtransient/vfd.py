"""Variable frequency drives: diode bridge, DC link and the inverters of the motors.

:class:`VFD` has the data of the drives for the cooling of a data center, see :mod:`qtransient.data_center`. All drives
together are one large one. :func:`connect` puts line reactors, six diodes and the capacitor of the DC link into the
circuit, and a current source that stands for the inverters. During a run :class:`Running` sets this source after every
sample, so that the motors get their power. When the DC voltage falls too low, the inverters stop. The diodes stay
connected, so the capacitor charges again as soon as the voltage of the grid returns.

The currents of a diode bridge have harmonics. :class:`Alone` finds what they are when everything repeats in every
cycle, and :class:`Bridge` and :mod:`qtransient._harmonics` join this with the network for a run that begins in steady
state.

docs/data_center.md has the equations, the sources, the checks and the limits.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np

from ._operating import BACK, TURN
from .perc import ASIDE, EARLY, PERC1, Connection

#: Mean DC voltage of a bridge over the voltage between two phases (RMS), and over the peak voltage of a phase.
MEAN, NOMINAL = 3 * math.sqrt(2) / math.pi, 3 * math.sqrt(3) / math.pi
#: Leakage resistances of a diode, and from both sides of the DC link to ground, in per unit.
OFF = LEAK = 1e6
#: Below this DC voltage in per unit the inverters draw less and less current, and none at zero.
FAINT = 0.1
#: The bridge alone: least and largest number of time steps in a cycle, the smallest change from cycle to cycle that
#: counts, and the most cycles.
FEWEST, MOST, STILL, CYCLES = 256, 720, 1e-7, 60
#: DC voltage in per unit from which the capacitor starts, and below which it has been emptied by a wrong guess.
FULL, EMPTY = 0.97, 0.5
#: From a space vector to the three phases.
PHASES = np.array([1, BACK, TURN])


@dataclass(frozen=True, repr=False)
class VFD:
    """Data of variable frequency drives (VFD) with a six-pulse diode bridge, for ``DataCenter(cooling=qt.VFD())``.

    The per-unit values refer to the rating of the drives, which is their power at the start over ``lfm``, and DC
    voltages to the mean voltage behind a bridge, 1.35 times the voltage between two phases. docs/data_center.md has
    the source of each default value.

    Parameters
    ----------
    lfm : float
        Load factor, the power at the start over the rating.
    reactor_pu : float
        Reactance of the line reactors. For a choke in the DC link give the reactance that it is worth on the AC side.
    resistance_pu : float
        Resistance of a phase: line reactor and diode.
    storage_s : float
        Energy of the capacitors in the DC links at 1 per unit of voltage, over the rating.
    ipmax_pu : float
        Largest DC current of the inverters. When the DC voltage is so low that they need more, their power falls.
    fcease, vcease_pu, tcease_s : float
        When the DC voltage has been below ``vcease_pu`` for ``tcease_s``, this share of the inverters stops.
    vrecon_pu, trecon_s, tramp_s, frecon : float
        When the DC voltage has been above ``vrecon_pu`` for ``trecon_s``, the share ``frecon`` of these starts again
        along a ramp that takes ``tramp_s``.
    """

    lfm: float = 0.8
    reactor_pu: float = 0.03
    resistance_pu: float = 0.01
    storage_s: float = 0.03
    ipmax_pu: float = 1.1
    fcease: float = 1.0
    vcease_pu: float = 0.65
    tcease_s: float = 0.0
    vrecon_pu: float = 0.9
    trecon_s: float = 60.0
    tramp_s: float = 30.0
    frecon: float = 1.0

    tdelay_s = 0.0  # which PERC1 has besides

    def __post_init__(self):
        for each in fields(self):
            value = getattr(self, each.name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"VFD: {each.name} must be a number, not {value!r}")
            least = each.name in ("lfm", "resistance_pu", "storage_s", "ipmax_pu")
            if not math.isfinite(value) or value < 0 or least and value == 0:  # some values cannot be zero
                raise ValueError(f"VFD: {each.name} must be finite and " + ("positive" if least else "not negative"))
        for name in ("fcease", "frecon"):
            if getattr(self, name) > 1:
                raise ValueError(f"VFD: {name} must lie between 0 and 1")
        if self.vcease_pu > self.vrecon_pu:
            raise ValueError("VFD: vcease_pu must not be larger than vrecon_pu")

    __repr__ = PERC1.__repr__

    def _checks(self):
        return [("v", True, self.vcease_pu, self.tcease_s, (0, self.trecon_s, self.tramp_s))]

    def _window(self):
        return self.vrecon_pu, math.inf

    def _draws(self, power, volts):
        """DC current of the inverters when the motors want this power at this DC voltage, all in per unit."""
        return min(max(power, 0.0) / max(volts, 1e-9), self.ipmax_pu * min(max(volts / FAINT, 0.0), 1.0))


class Alone:
    """A bridge by itself at voltages that repeat in every cycle, until its currents repeat as well.

    Voltages and currents are in per unit of the peak values of a phase, and powers of the rating. A space vector is a
    sum of parts with an order, which is how many times they turn in a cycle. It is negative if they turn backwards.
    ``volts`` has these parts at the beginning of a cycle. Between these voltages and the bridge there is a reactance
    ``x`` with a resistance ``r`` beside it.
    """

    def __init__(self, model, hertz, rated, dt, x=0.0, r=math.inf):
        from ._events import Stepper
        from .circuit import Circuit, Element

        self.model, self.w, self.rated, self.x, self.r = model, 2 * math.pi * hertz, 2 * math.pi * rated, x, r
        self.steps = min(max(round(1 / (hertz * dt)), FEWEST), MOST)
        self.dt, self.dc, self.seen, self.dc_volts = 1 / hertz / self.steps, 0.0, (None, 0j), np.zeros(1)
        net, self.ends = Circuit("bridge"), []  # nodes of the phases at the diodes
        for k, phase in enumerate("abc"):
            node = f"grid {phase}"
            net.add_voltage_source(f"V{phase}", node, "0", lambda t, k=k: self.voltage(t, k))
            for name, ohm, end in (("X", x, f"middle {phase}"), ("L", model.reactor_pu, phase)):
                if ohm > 0:
                    net.add_inductor(name + phase, node, end, ohm / self.rated)
                    if name == "X" and r < math.inf:
                        net.add_resistor("R" + phase, node, end, r)
                    node = end
            self.ends.append(node)
            for side, ends in (("+", (node, "plus")), ("-", ("minus", node))):
                net._add(Element(phase + side, "D", *ends, value=model.resistance_pu, off_ohm=OFF, forward_v=0.0))
        net.add_capacitor("C", "plus", "minus", 3 * model.storage_s / NOMINAL ** 2)
        net.add_current_source("I", "plus", "minus", lambda t: self.dc)
        for side in ("plus", "minus"):
            net.add_resistor(side, side, "0", LEAK)
        self.stepper = m = Stepper(net, self.dt, ())
        self.point, self.capacitor = m.zero(), m.branch["C"]
        self.legs = [[m.branch[phase + side] for phase in "abc"] for side in "+-"]

    def voltage(self, t, k):
        """Voltage of a phase before the impedance."""
        if self.seen[0] != t:
            self.seen = t, complex(np.exp(1j * self.w * t * self.orders) @ self.values)
        return (self.seen[1] * (1, BACK, TURN)[k]).real

    def impedance(self, orders):
        """What is in front of the bridge for parts of a space vector with these orders, in the steps of this run."""
        own = 1j * self.x * 2 / self.dt * np.tan(orders * self.w * self.dt / 2) / self.rated
        return own / (1 + own / self.r)

    def repeat(self, volts, power, at_bus=False, still=STILL):
        """Go on until a cycle ends as it began, except for a change of ``still``.

        The motors want this power, or together with the losses ``at_bus``.
        """
        self.orders, self.values = np.array(list(volts)), np.array(list(volts.values()))
        m, damp, lost = self.stepper, True, 0.0
        if self.dc_volts.mean() < EMPTY:
            self.point.vb[self.capacitor] = FULL * NOMINAL
        if not power:  # the capacitor has the highest voltage between two phases, and nothing flows
            turns = np.exp(1j * self.w * self.dt * np.outer(np.arange(self.steps), self.orders))
            self.point.vb[self.capacitor] = np.ptp(((turns @ self.values)[:, None] * PHASES).real, axis=1).max()
        currents, dc = np.empty((self.steps + 1, 3)), np.empty(self.steps + 1)
        for cycle in range(CYCLES):
            self.first, self.on, self.motors = self.point, m.on.copy(), power - lost if at_bus else power
            for k in range(self.steps + 1):
                p = self.point
                currents[k], dc[k] = p.ib[self.legs[0]] - p.ib[self.legs[1]], p.vb[self.capacitor]
                if k < self.steps:
                    self.dc = 1.5 / NOMINAL * self.model._draws(self.motors, dc[k] / NOMINAL)
                    self.point, damp = m.advance(p, damp, k * self.dt, (k + 1) * self.dt)
            before, lost = lost, self.model.resistance_pu * (currents[1:] ** 2).sum(axis=1).mean() / 1.5
            change = max(np.abs(currents[-1] - currents[0]).max(), abs(dc[-1] - dc[0]), abs(lost - before) * at_bus)
            if change <= still and (power or cycle):  # the first point above has no voltages of the nodes
                break
        self.parts = np.fft.fft(2 / 3 * currents[:-1] @ PHASES.conj()) / self.steps
        self.dc_volts = dc[:-1] / NOMINAL

    def current(self, order):
        """The part of the current with this order, at the beginning of a cycle."""
        return complex(self.parts[order])


@functools.lru_cache(maxsize=256)
def operating(model, volts, hertz):
    """Power of the motors, and that at the terminals, with which the drives take their load factor.

    The voltage at the terminals has no harmonics.
    """
    alone = Alone(model, hertz, hertz, 1 / (360 * hertz))
    alone.repeat({1: complex(volts)}, model.lfm, at_bus=True)
    return alone.motors, volts * alone.current(1).conjugate()


@dataclass(frozen=True)
class Placed:
    """Drives in a circuit."""

    name: str
    model: VFD
    va: float  # rating
    hertz: float
    nodes: tuple  # the phases
    sides: tuple  # nodes of the DC link, plus and minus
    inner: tuple  # nodes between reactors and diodes, or those of the phases
    currents: tuple  # names of the currents in the three phases
    coils: tuple  # names of the reactors, if there are any
    diodes: tuple  # names: three to plus, then three from minus
    capacitor: str
    leaks: tuple
    source: str  # the inverters
    low_v: float  # voltage between phases
    size: float  # voltage at the start in per unit
    motors: float  # power of the motors at the start in per unit
    taken: complex  # and that at the terminals

    @property
    def dc_v(self):
        """What 1 per unit of DC voltage is."""
        return MEAN * self.low_v


def connect(feeder, label, model, va, size, hertz):
    """Connect the drives behind a feeder. ``size`` is the voltage there at the start in per unit."""
    from .circuit import Element

    circuit, name, at = feeder.circuit, feeder.name, feeder.at
    ohm, dc_v = feeder.low_v ** 2 / va, MEAN * feeder.low_v
    motors, taken = operating(model, round(size, 9), hertz)
    if motors / size > model.ipmax_pu:
        raise ValueError(f"{name}: at {size:.3g} per unit of voltage the drives need a DC current of "
                         f"{motors / size:.3g} per unit, but ipmax_pu is {model.ipmax_pu:g}")
    plus, minus = sides = f"{name}.{label}.plus", f"{name}.{label}.minus"
    inner, coils = at, ()
    if model.reactor_pu:
        inner = tuple(f"{name}:{label} {phase}" for phase in "abc")
        coils = tuple(feeder.between(f"L {label}", at, inner, model.reactor_pu * ohm / (2 * math.pi * hertz)))
    diodes = []
    for side in "+-":
        for phase, node in zip("abc", inner):
            diodes.append(f"{name}:D {label} {phase}{side}")
            ends = (node, plus) if side == "+" else (minus, node)
            circuit._add(Element(diodes[-1], "D", *ends, value=model.resistance_pu * ohm, off_ohm=OFF * ohm,
                                 forward_v=0.0))
    capacitor, source = f"{name}:C {label}", f"{name}:i {label}"
    circuit._add(Element(capacitor, "C", plus, minus, value=2 * model.storage_s * va / dc_v ** 2))
    circuit.add_current_source(source, plus, minus, 0.0)
    leaks = tuple(f"{name}:R {label} {side}" for side in ("plus", "minus"))
    for leak, side in zip(leaks, sides):
        circuit._add(Element(leak, "R", side, "0", value=LEAK * ohm))
    feeder.parts |= {*diodes, *leaks, capacitor, source}
    currents = {f"{name}.{label}.{phase}": [(diodes[k], 1), (diodes[k + 3], -1)] for k, phase in enumerate("abc")}
    feeder.currents.update(currents)
    return Placed(name=f"{name}.{label}", model=model, va=va, hertz=hertz, nodes=at, sides=sides, inner=inner,
                  currents=tuple(currents), coils=coils, diodes=tuple(diodes), capacitor=capacitor, leaks=leaks,
                  source=source, low_v=feeder.low_v, size=size, motors=motors, taken=taken)


class Running:
    """The drives during a run."""

    def __init__(self, data, stepper, free):
        self.data, self.stepper, self.free, self.logic = data, stepper, free, Connection(data.model)
        self.volts, self.before = 0.0, None  # DC voltage at this sample and at the one before, in per unit
        self.start = None  # currents and voltages of the bridge at the start of a run in steady state
        self.base = data.va / data.dc_v  # DC current
        stepper.preset(data.source, 0.0)

    def wants(self, t):
        """Power that the motors want at the time t, in per unit."""
        return self.data.motors * self.stepper.orders[self.data.name](t)

    def charge(self, p):
        """Put the bridge into the first sample p: in steady state, or else only with charged capacitors."""
        data, m = self.data, self.stepper
        place = {m.net.nodes[node]: k for k, node in enumerate(m.net.unknown)}
        if self.start is None:
            amps, dc = np.zeros(3), math.sqrt(2) * data.low_v * data.size
            volts, on = [0.0] * 3 + [dc / 2, -dc / 2], np.zeros(6, dtype=bool)
        else:
            amps, dc, volts, on = self.start
        legs, c = [m.branch[name] for name in data.diodes], m.branch[data.capacitor]
        for node, value in zip((*(data.inner if data.coils else ()), *data.sides), volts[0 if data.coils else 3:]):
            p.vu[place[node]] = value
        m.on[[m.diode_names.index(name) for name in data.diodes]] = on
        m.settled = m.on.copy()
        m._apply_diodes()
        everywhere = np.zeros(len(m.net.nodes) + 1)
        everywhere[m.net.unknown], everywhere[m.net.known] = p.vu, p.vk
        own = [m.branch[name] for name in (*data.coils, *data.diodes, *data.leaks)]
        p.vb[own] = everywhere[m.net.br_a[own]] - everywhere[m.net.br_c[own]]
        p.ib[own] = m.y_r[own] * p.vb[own]  # leakage
        p.ib[own[:len(data.coils)]] = amps[:len(data.coils)]
        if self.start is not None:
            p.ib[legs] = np.maximum(np.concatenate((amps, -amps)), 0.0)
        p.vb[c], self.volts = dc, dc / data.dc_v
        p.ib[c] = p.ib[legs[:3]].sum() - p.amps[m.injected[data.source]] - p.ib[m.branch[data.leaks[0]]]

    def measure(self, now):
        """Read the sample. Return the complex power from the network and the signals."""
        data = self.data
        self.before, self.volts = self.volts, now.vdiff(*data.sides) / data.dc_v
        v, i = ([ask(name) for name in names] for ask, names in ((now.v, data.nodes), (now.i, data.currents)))
        taken = complex(v[0] * i[0] + v[1] * i[1] + v[2] * i[2],
                        ((v[1] - v[2]) * i[0] + (v[2] - v[0]) * i[1] + (v[0] - v[1]) * i[2]) / math.sqrt(3))
        seen = self.volts if now.t >= self.free - EARLY else 1.0  # nothing stops while the voltages build up
        self.logic.follow(now.t, seen, seen, data.hertz)
        given = self.volts * now.i(data.source) / self.base
        return taken, (taken.real, taken.imag, self.logic.share, self.volts, data.va * (self.wants(now.t) - given))

    def act(self, now):
        """Set the current of the inverters for the next sample."""
        later = now.t + (1 - ASIDE) * now.dt
        ahead = 2 * self.volts - self.before if now.step else self.volts
        self.stepper.hold(self.data.source, self.base * self.data.model._draws(
            self.logic.ahead(later) * self.wants(later), ahead), now.t)


class Bridge:
    """The drives of a device in steady state, in per unit of this device. See :mod:`qtransient._harmonics`."""

    def __init__(self, running, va):
        self.running, self.data, self.share = running, running.data, running.data.va / va
        self.order = max(running.stepper.orders[self.data.name](0.0), 0.0)
        self.power = self.share * self.order * self.data.taken  # what it takes from the fundamental
        self.second = 0j  # the current of the negative sequence that it draws
        self.alone = None

    def prepare(self, hertz, x, r):
        """Put a reactance with a resistance beside it in front of the bridge."""
        self.alone = Alone(self.data.model, hertz, self.data.hertz, self.running.stepper.dt, x * self.share,
                           r * self.share)

    def impedance(self, orders):
        """The impedance in front of the bridge for parts of a space vector with these orders."""
        return self.alone.impedance(orders) / self.share

    def meet(self, first, second, orders, behind, still):
        """Find the currents for the fundamental of the voltage at the terminals and its harmonics before the impedance.

        ``first`` and ``second`` are the voltages of both sequences, and ``behind`` has a value for each of the orders.
        Changes up to ``still`` do not matter. Return the currents of these orders.
        """
        own = self.impedance(1) * (self.power / first).conjugate(), self.impedance(-1) * self.second.conjugate()
        volts = {1: first + own[0], -1: second.conjugate() + own[1]}
        volts.update((order, value) for order, value in zip(orders.tolist(), behind) if value)
        self.alone.repeat(volts, self.order * self.data.motors, still=max(still, STILL))
        amps = self.share * self.alone.current(1)
        self.power = complex((volts[1] - self.impedance(1) * amps) * amps.conjugate())
        self.second = self.share * self.alone.current(-1).conjugate()
        return self.share * self.alone.parts[orders]

    def begin(self, orders):
        """Let the run begin with the currents of these harmonics, and with the protection at work."""
        self.running.free = 0.0
        alone, data, base = self.alone, self.data, math.sqrt(2 / 3) * self.data.low_v
        least = alone.dc_volts.min()
        if self.order * data.motors > data.model.ipmax_pu * least:
            raise ValueError(f"there is no steady state: the drives {data.name!r} need a DC current of "
                             f"{self.order * data.motors / least:.3g} per unit at {least:.3g} per unit of DC voltage, "
                             f"but ipmax_pu is {data.model.ipmax_pu:g}")
        now = sum(alone.current(order) + alone.current(-order) for order in (1, *orders))
        net, point, last = alone.stepper.net, alone.first, alone.dc_volts[0]
        place = {net.nodes[node]: k for k, node in enumerate(net.unknown)}
        volts = [base * point.vu[place[node]] if node in place else 0.0 for node in (*alone.ends, "plus", "minus")]
        amps = math.sqrt(2 / 3) * data.va / data.low_v * (now * PHASES).real
        self.running.start = amps, last * data.dc_v, volts, alone.on[[0, 2, 4, 1, 3, 5]]
        self.running.stepper.preset(data.source, self.running.base * data.model._draws(
            self.order * data.motors, last))
