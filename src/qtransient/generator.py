"""Synchronous generator with its exciter, governor and stabilizer.

:meth:`qtransient.Circuit.add_synchronous_generator` connects a :class:`Generator` to
three nodes. The simulation solves its equations together with those of the network, like those
of the models that users write. The controls of :mod:`qtransient.regulators` belong to these
equations, so they act without a delay. :mod:`qtransient._fleet` has the equations and calculates
all generators at once. Here are the data of one of them, its start and its steady state.

A generator that starts with a load is a voltage source at first, as in PSCAD. At the
handover :class:`RunningGenerator` finds the machine that is in steady state there.

docs/synchronous_generator.md has the equations, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from ._fleet import SIGNALS, Fleet
from ._operating import SHARE, Device
from .models import Model, Placed, Running
from .regulators import BESIDE, KINDS, SEXS, TGOV1, curve  # noqa: F401 (SEXS and TGOV1 were defined here)
from .sources import as_waveform, constant

#: Resistance from each terminal to ground, in per unit. It is the path to ground of a generator behind an open breaker.
#: Small errors in the voltage of an open phase decay through it. With less resistance its power would shift the
#: frequency of an island noticeably, since the angle adds this up.
LEAK = 1e7
#: Time (s) until the handover if the generator starts with a power, and the least number of cycles until then.
HOLD, FEWEST = 0.5, 3
#: The source corrects its voltage by this share of the error per second.
PULL = 60.0
#: Share of its reactance that acts as a resistance on currents that do not turn with the source, and the time
#: constant (s) of the filter that tells them apart.
DAMPING, CALM = 0.5, 10e-3
#: The source turns by at most this angle (rad) per second for one per unit of missing power, per unit of its
#: reactance. Its frequency follows with this time constant (s).
SWING, LAG = 100.0, 5e-3
#: Error of the saturation factor in steady state, and the most rounds to find it.
SETTLED, ROUNDS = 1e-13, 100
TINY = 1e-300
ROOT = math.sqrt(3)


class Core:
    """Saturation of the iron, in the way of the models GENROU, GENROE, GENSAL and GENSAE of PSS/E.

    Without saturation a flux linkage u needs a field voltage u. The factor S(u) tells how much more it takes: it
    is ``s10`` at 1 per unit and ``s12`` at 1.2. GENROU and GENSAL have a quadratic curve that starts at some flux
    linkage, GENROE and GENSAE an exponential one. In GENSAL only the flux of the field winding counts, in the others
    that behind the subtransient reactances. So their q axis saturates, too.
    """

    MODELS = "GENROU", "GENROE", "GENSAL", "GENSAE"

    def __init__(self, kind, s10, s12):
        self.field, self.steeper = kind == "GENSAL", kind in ("GENROE", "GENSAE")
        if not self.steeper:
            self.first, self.steep = curve(1.0, s10, 1.2, s12)
        elif s12 > s10:
            self.first, self.steep = s10, math.log(s12 / s10) / math.log(1.2)
        else:
            raise ValueError("the saturation must grow with the voltage")

    @property
    def kind(self):
        """Machines with the same kind of core can be calculated together."""
        return self.field, self.steeper

    def factor(self, u):
        """S(u), for one flux linkage or for many."""
        if self.steeper:
            return self.first * np.maximum(u, 0.0) ** self.steep
        return self.steep * np.maximum(u - self.first, 0.0) ** 2 * (u > 0) / np.maximum(u, TINY)


class Generator(Model):
    """Synchronous machine with a field winding, one damper in the d axis and one or two in the q axis.

    Its states are the currents of the stator in stationary coordinates, the flux linkages of
    the rotor, the speed, and the angle of the q axis in the frame that turns with the rated
    frequency, in per unit and radians. The voltage behind the subtransient reactances is a
    function of them, so the voltage of an open phase does not oscillate.

    A complex number holds a vector in the frame of the rotor: its share along the q axis
    minus j times that along the d axis.
    """

    terminals = "a", "b", "c"

    def __init__(self, *, rated_va, rated_v, frequency_hz, poles, ra, xl, d_axis, q_axis, inertia_s, damping_pu, x0,
                 core, exciter, governor, stabilizer, p_w, v_pu, angle_deg, hold_s, loose):
        """``d_axis``, ``q_axis``: synchronous, transient and subtransient reactance, then two open-circuit times.

        ``core`` is the saturation or None, and ``loose`` tells that nobody gave the power.
        """
        w0 = self._w0 = 2 * math.pi * frequency_hz
        self._va, self._line_v = rated_va, rated_v
        self._volts, self._amps = math.sqrt(2 / 3) * rated_v, math.sqrt(2 / 3) * rated_va / rated_v  # peak values
        self._rpm, self._nm = 120 * frequency_hz / poles, rated_va / (2 * w0 / poles)
        self._ra, self._xl, self._x0, self._twice_h, self._damping = ra, xl, x0, 2 * inertia_s, damping_pu

        # Leakage reactances and resistances of the windings of the rotor, see docs/synchronous_generator.md. A damper
        # that changes no reactance does not exist. Its leakage reactance is infinite, and its flux linkage rests.
        def leakage(before, after):
            return 1 / (1 / (after - xl) - 1 / (before - xl)) if after < before else math.inf

        (self._xd, xd1, self._xd2, td10, td20), (self._xq, xq1, self._xq2, tq10, tq20) = d_axis, q_axis
        self._xad, self._xaq = self._xd - xl, self._xq - xl
        self._xfd, self._x1d = leakage(self._xd, xd1), leakage(xd1, self._xd2)
        self._x1q, self._x2q = leakage(self._xq, xq1), leakage(xq1, self._xq2)
        self._rfd, self._r1d = (self._xad + self._xfd) / (w0 * td10), (xd1 - xl + self._x1d) / (w0 * td20)
        self._r1q = (self._xaq + self._x1q) / (w0 * tq10)
        self._r2q = (xq1 - xl + self._x2q) / (w0 * tq20) if tq20 else 0.0  # there may be no second damper
        self._r1d, self._r1q, self._r2q = (0.0 if r == math.inf else r for r in (self._r1d, self._r1q, self._r2q))

        self._core = core
        self._transient = self._xad / (self._xad + self._xfd)  # voltage behind X'_d per unit of flux of the field
        # Share of the saturation of the d axis that the q axis has
        self._other = 0.0 if core is None or core.field or self._x1q == math.inf else self._xaq / self._xad

        self._given = self._exciter = exciter  # as the caller gave it, and with the data that depend on the start
        self._governor, self._stabilizer = governor, stabilizer
        self.p_w, self.v_pu, self.efd_pu = p_w, v_pu, None  # set-points as functions of time
        self._more_v = self._more_p = 0.0  # what the controls need above their set-points in steady state
        self._held, self._until, self._loose = hold_s > 0, hold_s, loose
        self._source_x = (self._xd2 + self._xq2) / 2
        # The source changes its frequency with its power like the governor, as far as its reactance allows
        self._droop = min(governor._droop if governor else math.inf, SWING * self._source_x / w0)

        names = "_alpha", "_beta", "_fd", "_1d", "_1q", "_2q", "_speed", "_delta"
        self._zero = len(names)
        names += ("_zero",) * (x0 is not None)
        places = [len(names)]
        for kind, control in dict(_exciter=exciter, _governor=governor, _stabilizer=stabilizer).items():
            names += tuple(kind + state for state in control._states) if control else ()
            places.append(len(names))
        self._exc, self._gov, self._pss = map(slice, places, places[1:])
        if stabilizer:  # its input is mostly close to zero and passes one state after the other
            self._chain = 2 + len(stabilizer._states)
        self.states = {**dict.fromkeys(names, 0.0), "_speed": 1.0, "_delta": math.radians(angle_deg)}
        if not self._held:  # the machine turns without a load
            volts = v_pu(0.0)
            fd = volts * (1 + self._xfd / self._xad)
            efd = volts + self.lost(fd, volts, 0.0)[0]
            self.states.update(_fd=fd, _1d=volts)
            self.states.update(zip(names[self._exc.start:], self.controls_at_rest(0.0, volts, efd, 0.0, 1.0, 0.0)))

    # ------------------------------------------------------------------ equations
    def lost(self, fd, d, q):
        """Field voltage that the saturation takes in the d axis, and the same for the first damper of the q axis."""
        if not self._core:
            return 0.0, 0.0
        if self._core.field:
            behind = self._transient * fd
            return self._core.factor(behind) * behind, 0.0
        factor = self._core.factor(math.hypot(d, q))
        return factor * d, factor * q

    def source(self, t, values, turn, u, i):
        """Slopes of the first eight states while the generator is a source behind a reactance.

        ``turn`` is the direction of the frame of the source. In this frame u is the voltage and i the current.
        Integral control brings the voltage of the terminals to the set-point there. If the power is given, the
        frame turns until the source delivers it.
        """
        _, _, e_re, e_im, i_re, i_im, speed, _ = values[:8]
        volts, calm = self.v_pu(t), complex(i_re, i_im)
        behind = complex(volts + e_re, e_im) - self._ra * i - DAMPING * self._source_x * (i - calm)
        change = self._w0 / self._source_x * (behind - u) * turn
        error, settling, wanted = PULL * (volts - u), (i - calm) / CALM, 1.0
        if self.p_w is not None:
            wanted += self._droop * (self.p_w(t) / self._va - (u * i.conjugate()).real)
        return [change.real, change.imag, error.real, error.imag, settling.real, settling.imag,
                (wanted - speed) / LAG, self._w0 * (speed - 1)]

    # ----------------------------------------------------------------- controls
    def controls_at_rest(self, t, volts, efd, power, speed, delivers):
        """States of the controls in steady state. The set-points keep their values.

        ``power`` is that of the turbine and ``delivers`` that of the generator.
        """
        states, reference = [], power
        if self._exciter:
            self._exciter = self._given._completed(efd)
            wanted, states = self._exciter._at_rest(volts, efd)
            self._more_v = wanted - self.v_pu(t)
        else:
            self.efd_pu = constant(efd)
        if self._governor:
            reference, more = self._governor._at_rest(speed - 1, power)
            states = states + more
        if self.p_w is None:
            self.p_w = constant(power * self._va)
        self._more_p = reference - self.p_w(t) / self._va
        if self._stabilizer:
            heard = {"speed": speed - 1, "voltage": volts, "power": delivers, "accelerating power": power - delivers}
            states = states + self._stabilizer._at_rest(heard[self._stabilizer.signal])
        return states

    def missed(self, volts, efd, power, speed):
        """Controls that cannot carry this load in steady state, and what has to lie between their limits.

        A limit that is missed by no more than small errors moves there.
        """
        found = []
        for place, at in (("_exciter", (volts, efd)), ("_governor", (speed - 1, power))):
            control = getattr(self, place)
            if control and (beyond := control._beyond(*at)):
                upper, value = beyond
                if abs(value - control._range[upper]) > BESIDE:
                    found.append((control, value))
                else:
                    setattr(self, place, control._with_end(upper, value))
        return found

    # -------------------------------------------------------------- steady state
    def driven(self, u, i, speed):
        """Torque with which the machine delivers the current i at the voltage u."""
        return ((u * i.conjugate()).real + self._ra * abs(i) ** 2) / speed

    def excited(self, u, i, speed, extra=0.0):
        """Steady state with the voltage u and the current i.

        Return the angle from u to the q axis, the field voltage, the current in the frame of the rotor, the flux
        linkages of the rotor, and the torque of the machine. ``extra`` is what the trapezoidal rule adds to the
        speed at the subtransient reactances.
        """
        xq, factor, lost_d, lost_q, more_q = self._xq, 0.0, 0.0, 0.0, 0.0
        for _ in range(ROUNDS):
            behind = u + complex(self._ra, speed * xq + extra * self._xd2) * i
            angle = cmath.phase(behind) if behind else 0.0
            back = cmath.exp(-1j * angle)
            across, own = u * back, i * back
            i_d, i_q = -own.imag, own.real
            efd = (across.real + self._ra * own.real - extra * self._xq2 * own.imag) / speed - self._xd * own.imag
            gap_d, gap_q = efd - self._xad * i_d, -self._xaq * i_q
            fd = gap_d + self._xfd / self._xad * efd
            if not self._core:
                break
            d, q, more_q = efd - (self._xd - self._xd2) * i_d, (self._xq2 - xq) * i_q, (self._xq - xq) * i_q
            lost_d, lost_q = self.lost(fd, d, q)
            before, factor = factor, self._core.factor(math.hypot(d, q)) if self._other else 0.0
            if abs(factor - before) <= SETTLED:
                break
            xq = self._xq2 + (self._xq - self._xq2) / (1 + self._other * factor)  # as far as saturation leaves it
        torque = efd * i_q + (self._xq - self._xd) * i_d * i_q - more_q * i_d
        gap_q += more_q
        q1 = gap_q - self._x1q * lost_q / self._xad if self._other else gap_q
        return angle, efd + lost_d, own, [fd, gap_d, q1, gap_q], torque

    def make_room(self, u, i):
        """Move limits of the controls that exclude the steady state with this voltage and current at rated speed.

        Return what has changed.
        """
        _, efd, *_, torque = self.excited(u, i, 1.0)
        told, exciter = [], self._given and self._given._completed(efd)
        for place, control, at in (("_given", exciter, (abs(u), efd)), ("_governor", self._governor, (0.0, torque))):
            beyond = control and control._beyond(*at)
            if beyond and abs(beyond[1] - control._range[beyond[0]]) > BESIDE:  # a run gets over the rest
                before, after = getattr(self, place), getattr(self, place)._with_end(*beyond)
                setattr(self, place, after)
                told += [f"{type(control).__name__} {end} from {getattr(before, end):.4g} to {getattr(after, end):.4g}"
                         for end in vars(before) if end[0] != "_" and getattr(before, end) != getattr(after, end)]
        self._exciter = self._given and self._given._completed(efd)
        return told

    def take_over(self, t, values, u, i, speed, torque):
        """Become the machine that is in steady state with these mean values. Return its states and what it misses.

        ``values`` are the states of the source. The currents go on without a jump.
        """
        angle, efd, _, rotor, _ = self.excited(u, i, speed)
        power = speed * (torque + self._damping * (speed - 1))
        self._held = False
        states = [*values[:2], *rotor, speed, values[7] + angle, *values[self._zero:self._exc.start]]
        states += self.controls_at_rest(t, abs(u), efd, power, speed, (u * i.conjugate()).real)
        return states, self.missed(abs(u), efd, power, speed)

    def settle(self, u, i, second, zero, speed, extra):
        """Be the machine that delivers the current i at the voltage u in steady state.

        All are space vectors at t = 0. ``second`` and ``zero`` are currents of the other sequences. Return the states
        and what the controls miss.
        """
        angle, efd, _, rotor, torque = self.excited(u, i, speed, extra)
        power, delivers = speed * (torque + self._damping * (speed - 1)), (u * i.conjugate()).real
        if self._loose:
            self.p_w = constant(delivers * self._va)
        self._held, i = False, i + second
        states = [i.real, i.imag, *rotor, speed, angle + math.pi / 2] + [zero] * (self._x0 is not None)
        states += self.controls_at_rest(0.0, abs(u), efd, power, speed, delivers)
        return states, self.missed(abs(u), efd, power, speed)

    def as_source(self, values, _, u, i):
        """Results of the source: what a machine in steady state would have."""
        speed, volts, given = values[6], abs(u), u * i.conjugate()
        angle, efd, *_ = self.excited(u, i, speed)
        torque = self.driven(u, i, speed)
        return (speed * self._rpm, math.degrees(values[7] + angle), volts * self._line_v, given.real * self._va,
                given.imag * self._va, efd, efd, torque * self._nm, speed * torque * self._va)


class PlacedGenerator(Placed):
    """A generator and its place in a circuit."""

    family = Fleet,
    per_unit = True

    def start(self, stepper):
        return RunningGenerator(self, stepper.coupling)


class GeneratorAtWork(Device):
    """A generator in steady state. It holds its power and its voltage."""

    forms = True

    def __init__(self, running):
        model = self.model = running.model
        super().__init__(running, running.data.nodes, running.data.back, model._volts, model._amps, model._w0)
        self.power = None if model._loose else model.p_w(0.0) / model._va
        self.droop = model._governor._droop if model._governor else None
        self.level, self.angle = model.v_pu(0.0), model.states["_delta"] - math.pi / 2

    def others(self, field):
        model, rate = self.model, 1j * field.rate / self.w0
        return (1 / (model._ra + rate * (model._xd2 + model._xq2) / 2),
                0j if model._x0 is None else 1 / (model._ra + rate * model._x0))

    def misses(self, v, i, u, field, more):
        power = v * i.conjugate()
        return complex(self.wanted(field, more) - power.real, self.level - SHARE * power.imag - abs(v)), 0.0

    def begin(self, v, i, u, field, zero):
        second, single = self.others(field)
        states, missed = self.model.settle(v, i, -(second * self.second).conjugate(), -(single * zero).real,
                                           field.w / self.w0, (field.rate - field.w) / self.w0)
        self.running.within_limits(missed, "in steady state")
        self.running.fleet.stale = True
        return states


class RunningGenerator(Running):
    """A generator during a run."""

    def at_work(self):
        return GeneratorAtWork(self)

    together = True
    shown = ()

    def __init__(self, data, coupling):
        self.data, self.coupling, self.model = data, coupling, data.model
        self.fleet = next(family for family in coupling.families if data in family.members)
        self.row = self.fleet.members.index(data)
        self.fleet.running[self.row] = self
        _, _, self.place, self.volts, _ = self.fleet.parts[self.row]
        self.SIGNALS = SIGNALS if data.model._stabilizer else SIGNALS[:-1]
        self.past = []  # of the source: time, voltage, current, speed and torque at the samples of the last cycle
        coupling.told = True  # its voltage is there at once, so the first step has to be a damped one

    @property
    def column(self):
        """The column of its first signal among those of all models."""
        return self.fleet.column + self.row * len(SIGNALS)

    @property
    def samples(self):
        """The last samples of its signals."""
        self.fleet.settle()
        return self.fleet.table()[:, self.row]

    def wait(self, now):
        """After a sample, while the generator is a source: watch the last cycle, and hand over when it is time."""
        model, t, cycle = self.model, now.t, 2 * math.pi / self.model._w0
        values, _, u, i = self.fleet.seen(t, *self.fleet.split(self.coupling.here), self.row)
        self.past.append((t, u, i, values[6], model.driven(u, i, values[6])))
        while len(self.past) > 2 and self.past[1][0] < t - cycle:
            del self.past[0]
        if t < model._until - 1e-6 * now.dt:
            return
        own = self.coupling.here[self.place].tolist()
        states, missed = model.take_over(t, own, *self.means(t - cycle))
        self.within_limits(missed, f"at t = {t:g} s")
        self.coupling.jump(self.place, states)
        self.coupling.renew()
        self.fleet.stale = True

    def within_limits(self, missed, when):
        """Raise an error if the exciter or the governor cannot give what the load needs."""
        for control, value in missed:
            low, high = control._range
            raise ValueError(f"{self.data.name}: {when} the load needs a {control._what} of {value:.3g} per unit, but "
                             f"{type(control).__name__} gives {low:g} to {high:g}")

    def means(self, begin):
        """Mean values from ``begin`` to the last sample, by the trapezoidal rule."""
        rows = self.past
        (t0, *first), (t1, *second) = rows[:2]
        part = min(max((begin - t0) / (t1 - t0), 0.0), 1.0)
        rows = [(t0 + part * (t1 - t0), *(a + part * (b - a) for a, b in zip(first, second))), *rows[1:]]
        total = [0.0] * len(first)
        for (ta, *a), (tb, *b) in zip(rows, rows[1:]):
            total = [s + (tb - ta) / 2 * (p + q) for s, p, q in zip(total, a, b)]
        return [s / (rows[-1][0] - rows[0][0]) for s in total]

    def settings(self):
        return ["p_w", "v_pu" if self.model._exciter or self.model._held else "efd_pu"]

    def set(self, name, value):
        setattr(self.model, name, constant(value))
        self.fleet.renewed = True


def add(circuit, name, nodes, *, rated_va, rated_v, frequency_hz, poles, xd_pu, xq_pu, xd1_pu, xq1_pu, xd2_pu, xq2_pu,
        xl_pu, ra_pu, td10_s, tq10_s, td20_s, tq20_s, inertia_s, damping_pu, s10, s12, saturation, exciter, governor,
        stabilizer, p_w, v_pu, angle_deg, hold_s, neutral, x0_pu) -> None:
    """Connect a generator to a circuit. See Circuit.add_synchronous_generator."""
    from .circuit import Assembly, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    nodes = tuple("0" if is_ground(node) else node for node in nodes)
    if len(nodes) != 3 or len(set(nodes)) < 3 or not all(isinstance(node, str) and node for node in nodes):
        raise ValueError(f"{name}: give the names of three different nodes, one for each phase")

    def number(label, value, zero=False):
        value = float(value)
        if not math.isfinite(value) or value < 0 or (value == 0 and not zero):
            raise ValueError(f"{name}: {label} must be finite and {'not negative' if zero else 'positive'}")
        return value

    base = dict(rated_va=number("rated_va", rated_va), rated_v=number("rated_v", rated_v),
                frequency_hz=number("frequency_hz", frequency_hz))
    if isinstance(poles, bool) or poles != int(poles) or poles < 2 or poles % 2:
        raise ValueError(f"{name}: poles must be an even number, 2 or larger")
    if (xq1_pu is None) != (tq10_s is None):
        raise ValueError(f"{name}: a second damper in the q axis needs both xq1_pu and tq10_s")
    data = dict(xd_pu=xd_pu, xd1_pu=xd1_pu, xd2_pu=xd2_pu, xq_pu=xq_pu, xq1_pu=xq1_pu, xq2_pu=xq2_pu, xl_pu=xl_pu,
                td20_s=td20_s, tq10_s=tq10_s, tq20_s=tq20_s, inertia_s=inertia_s)
    data = {key: number(key, value) for key, value in data.items() if value is not None}
    data["td10_s"] = math.inf if td10_s == math.inf else number("td10_s", td10_s)  # a field that keeps its flux
    for order in ("xd_pu > xd1_pu >= xd2_pu > xl_pu", "xq_pu >= xq1_pu >= xq2_pu > xl_pu"):
        first, *rest = order.split()
        for sign, second in zip(rest[::2], rest[1::2]):
            if second not in data:
                continue
            if data[first] < data[second] or (sign == ">" and data[first] == data[second]):
                order = order if "xq1_pu" in data else order.replace("xq1_pu >= ", "")
                raise ValueError(f"{name}: the reactances must satisfy {order}")
            first = second
    d_axis = [data[key] for key in ("xd_pu", "xd1_pu", "xd2_pu", "td10_s", "td20_s")]
    if xq1_pu is None:  # the only damper has the subtransient data
        q_axis = [data["xq_pu"], data["xq2_pu"], data["xq2_pu"], data["tq20_s"], 0.0]
    else:
        q_axis = [data[key] for key in ("xq_pu", "xq1_pu", "xq2_pu", "tq10_s", "tq20_s")]
    s10, s12, core = number("s10", s10, zero=True), number("s12", s12, zero=True), None
    if saturation is None:
        saturation = "GENSAL" if xq1_pu is None else "GENROU"
    elif saturation not in Core.MODELS:
        raise ValueError(f"{name}: saturation must be one of {', '.join(Core.MODELS)}")
    if s10 and s12:
        try:
            core = Core(saturation, s10, s12)
        except ValueError:
            raise ValueError(f"{name}: s12 must be larger than s10, since the saturation grows with the flux") from None
    for label, control in dict(exciter=exciter, governor=governor, stabilizer=stabilizer).items():
        if control is not None and not isinstance(control, KINDS[label]):
            names = ", ".join(f"qtransient.{kind.__name__}" for kind in KINDS[label])
            raise TypeError(f"{name}: {label} must be one of {names}, or None")
    if stabilizer and not exciter:
        raise ValueError(f"{name}: a stabilizer acts through an exciter, so it needs one")

    loose, p_w, angle_deg = p_w is None, None if p_w is None else as_waveform(p_w), float(angle_deg)
    if hold_s is None:
        hold_s = HOLD if p_w is not None and p_w(0.0) else 0.0
    hold_s, shortest = number("hold_s", hold_s, zero=True), FEWEST / base["frequency_hz"]
    if 0 < hold_s < shortest:
        raise ValueError(f"{name}: hold_s must be 0 or at least {shortest:.3g} s, which is {FEWEST} cycles")
    if not hold_s:
        p_w = p_w or constant(0.0)
        if p_w(0.0):
            raise ValueError(f"{name}: with hold_s=0 the generator starts without a load, so p_w must start at 0")
    if not math.isfinite(angle_deg):
        raise ValueError(f"{name}: angle_deg must be finite")
    if neutral is not None:
        neutral = "0" if is_ground(neutral) else neutral
        if not isinstance(neutral, str) or not neutral or neutral in nodes:
            raise ValueError(f"{name}: neutral must be the name of a node that is not a phase")
        x0_pu = number("x0_pu", xl_pu if x0_pu is None else x0_pu)
    elif x0_pu is not None:
        raise ValueError(f"{name}: x0_pu has no effect without a neutral")
    machine = Generator(
        **base, poles=int(poles), ra=number("ra_pu", ra_pu, zero=True), xl=data["xl_pu"], d_axis=d_axis, q_axis=q_axis,
        inertia_s=data["inertia_s"], damping_pu=number("damping_pu", damping_pu, zero=True), x0=x0_pu, core=core,
        exciter=exciter, governor=governor, stabilizer=stabilizer, p_w=p_w, v_pu=as_waveform(v_pu),
        angle_deg=angle_deg, hold_s=hold_s, loose=loose)

    labels = tuple(f"{name}:{phase}" for phase in machine.terminals)  # currents into the machine
    ends = [*zip(machine.terminals, nodes), *([("neutral", neutral)] if neutral else [])]
    free = {f"{name}:leak {end}": node for end, node in ends if node != "0"}
    currents = {f"{name}.{phase}": [(label, -1)] for phase, label in zip(machine.terminals, labels)}
    taken = circuit._names & {name, *labels, *free, *currents}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")
    for leak, node in free.items():
        circuit.add_resistor(leak, node, "0", LEAK * base["rated_v"] ** 2 / base["rated_va"])
    circuit._names |= {name, *labels, *currents}
    circuit._models[name] = Assembly(
        f"S {name:<8} {','.join(nodes)}  synchronous generator, {base['rated_va']:g} VA, {base['rated_v']:g} V, "
        f"{int(poles)} poles" + "".join(f", {type(part).__name__}" for part in (exciter, governor, stabilizer) if part),
        frozenset(free), frozenset([*free, *labels]), currents)
    circuit._controlled[name] = PlacedGenerator(name, machine, nodes, (neutral or "0",) * 3, False, labels)
