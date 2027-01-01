"""Data centers: IT equipment behind uninterruptible power supplies, and the drives of its cooling.

:meth:`qtransient.Circuit.add_data_center` puts a transformer, the filter capacitors of the rectifiers and three
current sources into the circuit. :mod:`qtransient.vfd` adds the diode bridge and the DC link of the drives if the user
asks for them. During a run :class:`Running` sets the sources after every sample:

* A phase-locked loop follows the angle of the voltage at the rectifiers.
* The IT equipment and the cooling each want a power, and :mod:`qtransient.perc` tells the current that they draw
  for it. When the voltage falls too low, the power supplies change to their batteries, and the drives stop. Both
  return to the grid after a while.
* The rectifiers draw balanced currents in the frame of the loop. A resistor beside the sources is what they are for
  changes of the voltage that their controllers have not seen yet. The sources take away the current that it would
  draw at the voltage which the controllers know, up to the largest one that the DC links allow.

So the current is known one step ahead, as in :mod:`qtransient.grid_following`. There is no delay between the network
and the controls, and the result stays second order in the time step.

docs/data_center.md has the equations, the sources, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math
from collections import namedtuple
from dataclasses import dataclass, field, fields
from numbers import Real

import numpy as np

from . import grid_following, transformer, vfd
from ._feeder import Feeder, along_the_feeder, through_the_transformer
from ._operating import BACK, TURN, Device
from .grid_following import AWAKE
from .perc import EARLY, HEARS, LOWEST, PERC1, Electronics, Lag
from .sources import as_waveform
from .vfd import VFD

#: Voltage between phases at the rectifiers, if the bus has at least twice as much.
LOW_V = 480.0
#: How the protection looks at the voltage.
POSITIVE, PHASES = "positive", "phases"
#: Below this voltage the rectifiers draw less and less current, and none at zero.
FAINT = 0.1
#: Losses at the rated voltage over all ratings together. They let the voltage die out when no grid feeds it.
LOSSES = 2e-3
#: The reactive power of a diode bridge has settled when its share of the active power changes by less than this.
SAME = 1e-7


@dataclass(frozen=True, repr=False)
class DataCenter:
    """Data of a data center for :meth:`Circuit.add_data_center`.

    ``qt.DataCenter(lockout=3)`` changes one of the default values. docs/data_center.md has the source of each.

    Parameters
    ----------
    it : PERC1 or PERC2
        IT equipment behind uninterruptible power supplies. When they cease to take power from the grid, their
        batteries feed the equipment.
    cooling : PERC1, PERC2 or VFD
        Drives of chillers, pumps and fans. They have no battery. ``qt.VFD()`` gives them a diode bridge and a DC
        link, so their current has harmonics, and a dip of the voltage ends with a surge of power.
    fit, fcooling : float
        Shares of both in the active power behind the transformer, apart from losses of 0.2 % of the ratings. What is
        left is a resistance.
    lockout, window_s : int, float
        After ``lockout`` voltage dips within ``window_s`` seconds the IT equipment stays on its batteries and
        generators for the rest of the run. With 0 it always returns.
    watch : "positive" or "phases"
        Voltage that decides when both cease and return: the positive sequence, as in programs that calculate with
        phasors, or the RMS values of the three phases over one cycle, of which the worst one counts. A VFD looks at
        the voltage of its DC link instead.
    xxf_pu, rfdr_pu, xfdr_pu : float
        Reactance of the transformer, and resistance and reactance of a feeder behind it, on the base of all ratings
        together. What is zero does not exist.
    ltc : int
        If this is not 0, the start chooses the tap of the transformer that brings the voltage behind it closest to
        1 per unit, between 0.9 and 1.1 in steps of 0.00625. It stays there during a run.
    current_loop_s, pll_hz : float
        Time constant of the current controllers and bandwidth of the phase-locked loop of the rectifiers.
    filter_x_pu, capacitor_pu, damping_pu : float
        Filter of the rectifiers: reactance of the inductors, susceptance of the capacitors and the resistance in
        series with these. The rectifiers make up for the reactive power of the capacitors.
    dc_pu : float
        Voltage of the DC links over the peak voltage between two phases. The rectifiers cannot make more than this.
    """

    it: PERC1 = PERC1(vcease_pu=0.7, tcease_s=0.02, vrecon_pu=0.9, trecon_s=5.0, tramp_s=10.0)
    cooling: PERC1 | VFD = PERC1(vcease_pu=0.7, tcease_s=0.1, vrecon_pu=0.9, trecon_s=60.0, tramp_s=30.0)
    fit: float = 0.8
    fcooling: float = 0.2
    lockout: int = 0
    window_s: float = 60.0
    watch: str = POSITIVE
    xxf_pu: float = 0.08
    rfdr_pu: float = 0.0
    xfdr_pu: float = 0.0
    ltc: int = 1
    current_loop_s: float = 4e-4
    pll_hz: float = 15.0
    filter_x_pu: float = 0.05
    capacitor_pu: float = 0.05
    damping_pu: float = 0.5
    dc_pu: float = 1.18

    # What a composite load has besides, see qtransient._feeder
    tfixhs = tfixls = 1.0
    tmin, tmax, step = 0.9, 1.1, 0.00625
    vmin_pu, vmax_pu = 0.9875, 1.0125
    rcmp_pu = xcmp_pu = 0.0

    def __post_init__(self):
        for name, kinds, wanted in (("it", PERC1, "a PERC1 or a PERC2"),
                                    ("cooling", (PERC1, VFD), "a PERC1, a PERC2 or a VFD")):
            if not isinstance(getattr(self, name), kinds):
                raise TypeError(f"DataCenter: {name} must be {wanted}, not {getattr(self, name)!r}")
        if self.watch not in (POSITIVE, PHASES):
            raise ValueError(f"DataCenter: watch must be 'positive' or 'phases', not {self.watch!r}")
        for each in fields(self):
            value = getattr(self, each.name)
            if each.name in ("it", "cooling", "watch"):
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"DataCenter: {each.name} must be a number, not {value!r}")
            least = each.name in ("window_s", "current_loop_s", "pll_hz", "filter_x_pu", "capacitor_pu", "dc_pu")
            if not math.isfinite(value) or value < 0 or least and value == 0:  # some values cannot be zero
                raise ValueError(f"DataCenter: {each.name} must be finite and "
                                 + ("positive" if least else "not negative"))
        if self.lockout != int(self.lockout):
            raise ValueError("DataCenter: lockout must be a whole number")
        if not 0 < self.fit + self.fcooling <= 1 + 1e-9:
            raise ValueError("DataCenter: fit and fcooling together must be more than 0 and at most 1")

    __repr__ = PERC1.__repr__

    def _parts(self):
        """The two electronic loads: name, share and data."""
        return [(name, share, data) for name, share, data in (
            ("it", self.fit, self.it), ("cooling", self.fcooling, self.cooling)) if share]


#: One electronic load of a data center: its rating over that of the data center, and its reactive current beyond the
#: power factor in per unit.
Part = namedtuple("Part", "name rating data extra")


@dataclass(frozen=True)
class Placed:
    """A data center in a circuit, in SI units. Voltages and currents are peak values of a phase at the rectifiers.

    ``inner`` has the voltages behind the bus at the start, over that of their phase at the bus.
    """

    name: str
    nodes: tuple
    model: DataCenter
    parts: tuple
    volts: float
    amps: float
    omega: float
    pll_kp: float  # rad/s and rad/s^2 per unit of voltage
    pll_ki: float
    beside: complex  # admittance of the filter capacitors and of the resistor beside the sources, in per unit
    forward_s: float  # time constant with which the controllers see the voltage
    rest: float  # conductance of what is left, in per unit
    start_pu: float
    hold_s: float
    orders: dict  # name of a set-point -> waveform
    inner: dict = field(default_factory=dict)
    drives: vfd.Placed | None = None  # with a diode bridge

    def start(self, stepper):
        return Running(self, stepper)

    def own(self, known):
        """What the elements beside the sources draw at the voltage that the controllers know."""
        return self.beside * known * min(self.model.dc_pu / max(abs(known), 1e-9), 1.0)


class Cycle:
    """RMS values of the three phases over one cycle."""

    def __init__(self, dt, hertz):
        self.dt, self.back = dt, 1 / hertz / dt  # samples in one cycle
        self.whole, self.over = int(self.back), self.back - int(self.back)
        self.size = self.whole + 2
        self.sums = [[0.0] * 3 for _ in range(self.size)]  # integrals of the squares up to each of the last samples
        self.at, self.last = 0, (0.0,) * 3

    def fill(self, phases, w):
        """Be in steady state. ``phases`` are complex peak values at the sample from which the run starts."""
        for k in range(self.size):  # k samples ago
            t = -k * self.dt
            self.sums[-k % self.size] = [abs(x) ** 2 / 2 * (t + math.sin(2 * (w * t + cmath.phase(x))) / (2 * w))
                                         for x in phases]
        self.at, self.last = 0, tuple(x.real ** 2 for x in phases)

    def step(self, x):
        """Take the phase voltages of a sample. Return the smallest and the largest RMS value."""
        squares = [value * value for value in x]
        now = [old + self.dt / 2 * (first + last) for old, first, last in zip(self.sums[self.at], self.last, squares)]
        self.at, self.last = (self.at + 1) % self.size, squares
        self.sums[self.at] = now
        one, two = self.sums[(self.at - self.whole) % self.size], self.sums[(self.at - self.whole - 1) % self.size]
        means = [(total - a - self.over * (b - a)) / (self.back * self.dt) for total, a, b in zip(now, one, two)]
        return math.sqrt(max(min(means), 0.0)), math.sqrt(max(means))


class Running(grid_following.Running):
    """One data center during a run. Voltages ``v`` are in the frame of the phase-locked loop."""

    def __init__(self, data, stepper):
        self.data, self.stepper, self.orders = data, stepper, stepper.orders
        self.sources = [f"{data.name}:i{phase}" for phase in "abc"]
        self.orders.update(data.orders)
        self.hertz, model = data.omega / (2 * math.pi), data.model
        self.parts = []
        for part in data.parts:
            name = f"{data.name}.{part.name}"
            most = model.lockout if part.name == "it" else 0
            self.parts.append(Electronics(part.data, stepper.dt, lambda t, name=name: self.orders[name](t),
                                          loop_s=model.current_loop_s, most=int(most), window_s=model.window_s))
            self.parts[-1].extra, self.parts[-1].v0 = part.extra, data.start_pu
        self.cycle = Cycle(stepper.dt, self.hertz) if model.watch == PHASES else None
        self.drives = vfd.Running(data.drives, stepper, data.hold_s) if data.drives else None
        self.known, self.past = Lag(stepper.dt, data.forward_s, 0j), None  # voltage that the controllers know
        self.awake, self.free = False, data.hold_s
        self.angle, self.omega, self.drift = 0.0, data.omega, 0.0  # the loop: angle, frequency, integral
        self.v, self.before = 0j, None
        self.SIGNALS = ("p", "q", "v", "hz", *(f"{load}.{name}" for load in [part.name for part in data.parts]
                                               + ["cooling"] * bool(data.drives) for name in (
            "p", "q", "on", "v", "backup" if load == "it" else "missing")), "dips")

    def at_work(self):
        return AtWork(self)

    def follow(self, v, h):
        """The loop does not drift further away than it can come back from without losing its lock."""
        super().follow(v, h)
        most = math.sqrt(self.data.pll_ki)
        beyond = self.drift - min(max(self.drift, -most), most)
        self.drift, self.omega = self.drift - beyond, self.omega - beyond

    def settle(self, v, omega, waves, harmonics=()):
        """Be in steady state one step before the first sample. v is the space vector at t = 0 in per unit.

        ``harmonics`` are further parts of it at t = 0, see :meth:`AtWork.swing`. ``waves`` has the angular frequency
        and the complex voltages of the phases at t = 0, for the fundamental and then for each harmonic.
        """
        data, turned, swaying = self.data, cmath.phase(v), []
        self.awake, self.free, self.angle = True, 0.0, turned - omega * self.stepper.dt
        self.omega, self.drift = omega, omega - data.omega
        known = self.known.value = here = complex(abs(v))
        for rate, part, angle in harmonics:
            back = cmath.exp(-1j * rate * self.stepper.dt)
            part -= 1j * abs(v) * angle  # seen from the loop
            heard = part / (1 + 1j * rate * data.forward_s)
            here, known, turned = here + part * back, known + heard, turned + angle.real
            self.known.value += heard * back
            quick = 1j * rate * angle * back
            self.angle, self.omega = self.angle + (angle * back).real, self.omega + quick.real
            self.drift += (quick * data.pll_ki / (1j * rate * data.pll_kp + data.pll_ki)).real
            swaying.append((rate, part * back, quick / data.omega))
        self.v = here * data.volts
        for part in self.parts:
            part.settle(abs(v), omega / data.omega - 1)
            part.sway(swaying)
        if self.cycle:
            back = math.sqrt(2) * cmath.exp(-1j * omega * self.stepper.dt)  # one step before the first sample
            self.cycle.fill([x * back for x in waves[0][1]], omega)
            for k in range(self.cycle.size, 0, -1) if harmonics else ():  # the last cycle again, with its harmonics
                turns = [(math.sqrt(2) * cmath.exp(-1j * w * k * self.stepper.dt), phases) for w, phases in waves]
                self.cycle.step([sum((turn * phases[x]).real for turn, phases in turns) for x in range(3)])
        i = self.drawn(known) * cmath.exp(1j * turned) * data.amps
        for source, turn in zip(self.sources, (1, BACK, TURN)):
            self.stepper.preset(source, (i * turn).real)

    def drawn(self, known):
        """What the sources take at the next sample, in per unit and in the frame of the loop."""
        return sum(own.rating * part.next for own, part in zip(self.data.parts, self.parts)) - self.data.own(known)

    def measure(self, now):
        """Read the sample and carry the loop and both loads to it."""
        data = self.data
        phases = [now.v(node) for node in data.nodes]
        v = self.vector(phases)
        if self.awake:
            self.before, self.past = self.omega, self.v / data.volts
            self.follow(v, now.dt / 2)
        elif abs(v) > AWAKE * data.volts:
            self.awake, self.angle = True, cmath.phase(v)
        self.v = v * cmath.exp(-1j * self.angle)
        if self.awake:
            here = self.v / data.volts
            self.known.step(here if self.past is None else self.past, here)
        rms = self.cycle and self.cycle.step([x * math.sqrt(2) / data.volts for x in phases])
        seen = rms if now.t >= self.free - EARLY else (1.0, 1.0)  # nothing ceases while the voltages build up
        v, df, base = self.v / data.volts, self.omega / data.omega - 1, 1.5 * data.volts * data.amps
        power, row = data.rest * abs(v) ** 2 * base, []
        for own, part in zip(data.parts, self.parts):
            if self.awake:
                part.measure(now.t, v, df, self.hertz, seen)
            taken = own.rating * base * v * part.i.conjugate()
            power += taken
            row += (taken.real, taken.imag, part.logic.share, rms[0] if rms else part.level,
                    own.rating * base * own.data.lfm * part.order(now.t) - taken.real)
        if self.drives:
            taken, more = self.drives.measure(now)
            power, row = power + taken, [*row, *more]
        self.samples[now._row] = (power.real, power.imag, math.sqrt(1.5) * abs(self.v), self.omega / (2 * math.pi),
                                  *row, len((self.parts[0] if self.parts else self.drives).logic.times))

    def act(self, now):
        """Set the currents for the next sample."""
        if self.drives:
            self.drives.act(now)
        if not self.awake:
            return
        here, omega = self.v / self.data.volts, self.omega
        ahead = here
        if self.before is not None:
            omega, ahead = 1.5 * omega - 0.5 * self.before, 2 * here - self.past
        known = self.known.ahead(here, ahead)
        shares = [min(max(each.real / FAINT, 0.0), 1.0) for each in (self.known.value, known)]
        for part in self.parts:
            part.plan(now.t, *shares)
        self.inject(now, self.drawn(known) * self.data.amps, omega)


class AtWork(Device):
    """A data center in steady state. Its current follows from the voltage."""

    def __init__(self, running):
        data = running.data
        super().__init__(running, data.nodes, ("0",) * 3, data.volts, data.amps, data.omega)
        if running.drives:
            self.bridge = vfd.Bridge(running.drives, 1.5 * data.volts * data.amps)

    def taken(self, size, field=None):
        """What the sources take for a voltage of this size."""
        data, df = self.running.data, field.w / self.w0 - 1 if field and size >= HEARS else 0.0
        return sum(own.rating * part.draws(size, df, self.part)
                   for own, part in zip(data.parts, self.running.parts)) - data.own(size)

    def drawn(self, size, field=None):
        """What the sources and the drives take for a voltage of this size."""
        total = self.taken(size, field)
        return total + self.part * self.bridge.power.conjugate() / max(size, LOWEST) if self.bridge else total

    def others(self, field):
        data = self.running.data  # in the frame of the loop the negative sequence turns back twice as fast
        return -data.beside.conjugate() / (1 + 2j * field.w * data.forward_s), 0j

    def harmonic(self, field, order):
        data, w = self.running.data, field.w / order
        return (-data.beside / (1 + 1j * (order - 1) * w * data.forward_s),
                -data.beside.conjugate() / (1 + 1j * (order + 1) * w * data.forward_s), 0j)

    def swing(self, v, w, orders, volts):
        """What these parts of the voltage do in the frame of the loop: their rates there, the parts, and its angle.

        The loop follows the part of the voltage across its axis a little. Two parts that turn in opposite directions
        act on it together.
        """
        data, size = self.running.data, abs(v)
        rates, parts = (orders - 1) * w, volts * size / v
        mirror = dict(zip(orders.tolist(), parts.conj()))
        across = (parts - [mirror.get(2 - order, 0j) for order in orders.tolist()]) / 2j
        gain = 1j * rates * data.pll_kp + data.pll_ki
        return rates, parts, gain / (size * gain - rates ** 2) * across

    def added(self, v, w, orders, volts):
        """Currents that the sources take besides those of :meth:`harmonic`, because the angle of the loop swings."""
        data, size = self.running.data, abs(v)
        if not data.parts:
            return np.zeros(orders.size)
        rates, _, angles = self.swing(v, w, orders, volts)
        heard = data.beside / (1 + 1j * rates * data.forward_s)
        return 1j * angles * (self.taken(size) + size * heard) * v / size

    def guess(self, v):
        return -self.drawn(max(abs(v), 0.5)) * v / abs(v)

    def misses(self, v, i, u, field, more):
        size = abs(v)
        return (i + self.drawn(size, field) * v / size if size > AWAKE else i), 0.0

    def begin(self, v, i, u, field, zero):
        size, data = abs(v), self.running.data
        for own, part in zip(data.parts, self.running.parts):
            most, wanted = part.most, part.power(0.0)[0] / size
            if wanted > most * (1 + 1e-9):
                label = "IT equipment" if own.name == "it" else own.name
                raise ValueError(f"there is no steady state: the {label} of {data.name!r} needs a current of "
                                 f"{wanted:.3g} per unit at {size:.3g} per unit of voltage, but its limit is {most:g}")
        if self.bridge:
            self.bridge.begin([order for order, *_ in self.harmonics])
        waves = [(field.w, self.phases(v, self.second, zero))]
        waves += [(order * field.w, self.phases(one, two)) for order, _, one, two in self.harmonics]
        parts = np.array([(sign * order, part) for order, _, one, two in self.harmonics
                          for sign, part in ((1, one), (-1, two.conjugate()))]).reshape(-1, 2).T
        self.running.settle(v, field.w, waves, list(zip(*(
            each.tolist() for each in self.swing(v, field.w, parts[0].real, parts[1])))))

    @staticmethod
    def phases(first, second, zero=0j):
        """Voltages of the phases for these sequences."""
        return [first * turn + second * back + zero for turn, back in zip((complex(1), BACK, TURN), (1, TURN, BACK))]


def add(circuit, name, nodes, *, p_w, q_var, rated_v, frequency_hz, model, it_load, cooling_load, v_pu, group, low_v,
        hold_s) -> None:
    """Add transformer, feeder, capacitors and current sources. See Circuit.add_data_center."""
    from .circuit import Assembly, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    nodes = () if isinstance(nodes, str) else tuple(nodes)
    if len(nodes) != 3 or not all(isinstance(node, str) and node for node in nodes):
        raise ValueError(f"{name}: nodes needs three node names, for phases a, b and c")
    if len(set(nodes)) < 3 or any(map(is_ground, nodes)):
        raise ValueError(f"{name}: the three nodes must differ, and none of them can be ground")
    if not isinstance(model, DataCenter):
        raise TypeError(f"{name}: model must be a qtransient.DataCenter, not {model!r}")

    def number(label, value, kind="positive"):
        value = float(value)
        if not math.isfinite(value) or kind and (value < 0 or value == 0 and kind == "positive"):
            raise ValueError(f"{name}: {label} must be finite" + f" and {kind}" * bool(kind))
        return value

    power, volts, line_v = number("p_w", p_w), number("v_pu", v_pu), number("rated_v", rated_v)
    w, hold_s = 2 * math.pi * number("frequency_hz", frequency_hz), number("hold_s", hold_s, "not negative")
    if model.xxf_pu:
        low_v = min(LOW_V, line_v / 2) if low_v is None else number("low_v", low_v)
    else:
        low_v = line_v
    transformer.connections(group)
    shares = model._parts()
    left = max(1 - sum(share for _, share, _ in shares), 0.0)
    if left < 1e-9:
        left = 0.0
    ratings = sum(share / data.lfm for _, share, data in shares) + left  # for one watt
    va = power * ratings

    # The operating point from the bus to the loads, whose reactive power follows from that at the bus or gives it
    var = 0.0 if q_var is None else number("q_var", q_var, "")
    bridged = [each for each in shares if isinstance(each[2], VFD)]
    factors = {label: 0.0 if isinstance(data, VFD) else data.qpratio for label, _, data in shares}
    for _ in range(20):
        for _ in range(100):
            tap, low, amps = through_the_transformer(model, complex(power, var) / va, volts)
            part, end = along_the_feeder(model, low, amps)
            given = end * amps.conjugate()
            if not (given.real > 0 and 0.5 < abs(end) < 1.5):
                raise ValueError(f"{name}: behind the transformer and the feeder {given.real * va:.3g} W and "
                                 f"{abs(end):.3g} per unit of voltage would be left. Check the reactive power and the "
                                 "impedances")
            useful = given.real - LOSSES * abs(end) ** 2
            natural = sum(share * factors[label] for label, share, _ in shares) * useful
            if q_var is not None or abs(natural - given.imag) < 1e-13:
                break
            var += (natural - given.imag) * va
        before = dict(factors)
        for label, _, data in bridged:  # the reactive power of a diode bridge depends on its voltage
            taken = vfd.operating(data, round(abs(end), 9), frequency_hz)[1]
            factors[label] = taken.imag / taken.real
        if all(abs(factors[label] - before[label]) < SAME for label in factors):
            break
    size, shares = abs(end), [each for each in shares if not isinstance(each[2], VFD)]
    electronic = useful * sum(share for _, share, _ in shares)
    more = 0.0 if q_var is None else given.imag - natural  # reactive power beyond the power factors
    if q_var is not None and not shares:
        raise ValueError(f"{name}: q_var needs IT equipment, because the reactive power of a diode bridge follows from "
                         "its voltage")
    parts = tuple(Part(label, share * useful / data.lfm, data, more / electronic * data.lfm / size)
                  for label, share, data in shares)
    rest = left * useful / size ** 2 + LOSSES

    feeder = Feeder(circuit, name, nodes, va=va, line_v=line_v, low_v=low_v, w=w, volts=volts)
    feeder.transformer(model, group, tap, low)
    feeder.line(model, part, low, end, amps)
    ohm, at = feeder.ohm, feeder.at
    own, turned, beside = [feeder.between("R rest", at, "000", ohm / rest)], end / volts * feeder.turn, 0j
    if parts:
        b, damping = (value * sum(each.rating for each in parts) ** sign for value, sign in (
            (model.capacitor_pu, 1), (model.damping_pu, -1)))
        inside, star = tuple(f"{name}:c{phase}" for phase in "abc"), (f"{name}:s",) * 3
        if damping:
            own.append(feeder.between("R filter", at, inside, damping * ohm))
        filters = feeder.between("C filter", inside if damping else at, star, b / ohm / w)
        if not damping:
            own.append(filters)
        quick = model.current_loop_s * w / model.filter_x_pu * sum(each.rating for each in parts)  # a conductance
        own.append(feeder.between("R rectifier", at, star, ohm / quick))
        beside = quick + 1 / (damping + 1 / (1j * b))
        feeder.inner.update((node, turned * (1 - damping / (damping - 1j / b))) for node in inside if damping)
    drives = None
    for label, share, data in bridged:
        drives = vfd.connect(feeder, label, data, share * useful / data.lfm * va, size, frequency_hz)
        if not part and not model.xxf_pu:
            for phase in "abc":
                feeder.currents[f"{name}.{phase}"] += feeder.currents[f"{name}.{label}.{phase}"]
    sources = tuple(f"{name}:i{phase}" for phase in "abc")
    for source, node in zip(sources, at):
        circuit.add_current_source(source, node, "0", 0.0)
    feeder.parts |= {*sources}
    feeder.close(model, part, *own, sources)

    base_v, base_i = math.sqrt(2 / 3) * low_v, math.sqrt(2 / 3) * va / low_v
    orders = {"it": as_waveform(it_load), "cooling": as_waveform(cooling_load)}
    bandwidth = 2 * math.pi * model.pll_hz
    circuit._names |= {name, *feeder.currents}
    kinds = ", ".join(f"{100 * share:.3g} % {label}" for label, share in (
        *((label.replace("it", "IT") + " with a diode bridge" * isinstance(data, VFD), share)
          for label, share, data in model._parts()), ("other", left)) if share)
    circuit._models[name] = Assembly(
        f"Z {name:<8} {','.join(nodes)}  data center, {power / 1e6:g} MW and {var / 1e6:.4g} Mvar at "
        f"{volts * line_v / 1e3:g} kV, {kinds}", frozenset(feeder.parts), frozenset(feeder.parts), feeder.currents)
    circuit._controlled[name] = Placed(
        name=name, nodes=at, model=model, parts=parts, volts=base_v, amps=base_i, omega=w,
        pll_kp=math.sqrt(2) * bandwidth, pll_ki=bandwidth ** 2, beside=beside, forward_s=model.current_loop_s / 2,
        rest=rest, start_pu=size, hold_s=hold_s,
        orders={f"{name}.{label}": orders[label] for label, *_ in model._parts()}, inner=feeder.inner, drives=drives)
