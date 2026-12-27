"""Synchronous generator with its exciter and governor.

:meth:`qtransient.Circuit.add_synchronous_generator` connects a :class:`Generator` to
three nodes. It is a model like those that users write, see :mod:`qtransient.models`, so
the simulation solves its equations together with those of the network. The exciter and
the governor belong to these equations, so they act without a delay.

A generator that starts with a load is a voltage source at first, as in PSCAD. At the
handover :class:`RunningGenerator` finds the machine that is in steady state there.

docs/synchronous_generator.md has the equations, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, fields

from ._operating import SHARE, Device
from .models import Model, Placed, Running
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
#: Below this speed, in per unit, the torque of the turbine no longer grows.
SLOWEST = 0.01
#: A field voltage or a power at the start may lie outside its limits by this much, because of rounding errors.
BESIDE = 1e-6
ROOT = math.sqrt(3)


class _Control:
    """What exciters and governors have in common. A drive moves each state, over the time constant of the state."""

    def _check(self, positive, zero):
        """Turn the data into finite numbers and check their signs."""
        for field in fields(self):
            value = float(getattr(self, field.name))
            strict, loose = field.name in positive, field.name in zero
            if not math.isfinite(value) or (strict and value <= 0) or (loose and value < 0):
                need = "finite" + " and positive" * strict + " and not negative" * loose
                raise ValueError(f"{type(self).__name__}: {field.name} must be {need}")
            object.__setattr__(self, field.name, value)

    def _clip(self, value):
        low, high = self._limits
        return min(max(value, low), high)

    def _slopes(self, drives, stop):
        """Derivatives of the states. The limited one rests unless ``stop`` is 0."""
        return [0.0 if not seconds or (stop and k == self._limited) else drive / seconds
                for k, (drive, seconds) in enumerate(zip(drives, self._seconds))]

    def _after(self, value, drive, stop):
        """Where the limited state rests after a sample: -1 at its lower limit, 1 at its upper one, or 0."""
        low, high = self._limits
        if stop:
            return stop if stop * drive >= 0 else 0
        return 1 if value > high else -1 if value < low else 0


@dataclass(frozen=True)
class SEXS(_Control):
    """Simplified excitation system, known as SEXS.

    The voltage error passes a lead-lag block (1 + s ``ta_tb`` ``tb_s``) / (1 + s ``tb_s``) and
    then the block ``k`` / (1 + s ``te_s``). Its output is the field voltage, which stays
    between ``emin_pu`` and ``emax_pu``. 1 per unit gives rated voltage at no load. ``tr_s``
    is the time constant of the voltage measurement.
    """

    k: float = 100.0
    ta_tb: float = 0.1
    tb_s: float = 10.0
    te_s: float = 0.05
    emin_pu: float = -5.0
    emax_pu: float = 5.0
    tr_s: float = 0.0

    _states = "_measured", "_lead", "_efd"
    _limited = 2

    def __post_init__(self):
        self._check(positive=("k", "te_s"), zero=("ta_tb", "tb_s", "tr_s"))
        if self.emin_pu >= self.emax_pu:
            raise ValueError("SEXS: emin_pu must be smaller than emax_pu")

    @property
    def _seconds(self):
        return self.tr_s, self.tb_s, self.te_s

    @property
    def _limits(self):
        return self.emin_pu, self.emax_pu

    def _drives(self, reference, volts, states):
        measured, lead, efd = states
        error = reference - (measured if self.tr_s else volts)
        if not self.tb_s:
            lead = error
        return volts - measured, error - lead, self.k * (lead + self.ta_tb * (error - lead)) - efd

    def _at_rest(self, volts, efd):
        """Reference and states that give this field voltage in steady state."""
        return volts + efd / self.k, [volts, efd / self.k, efd]


@dataclass(frozen=True)
class TGOV1(_Control):
    """Steam turbine with its governor, known as TGOV1.

    The load reference minus the deviation of the speed over the droop ``r_pu`` moves the valve,
    with the time constant ``t1_s`` and between ``vmin_pu`` and ``vmax_pu``. The turbine follows
    with (1 + s ``t2_s``) / (1 + s ``t3_s``), and ``dt_pu`` is its damping. If ``t2_s`` and
    ``t3_s`` are zero, it follows at once.
    """

    r_pu: float = 0.05
    t1_s: float = 0.5
    vmax_pu: float = 1.0
    vmin_pu: float = 0.0
    t2_s: float = 3.0
    t3_s: float = 10.0
    dt_pu: float = 0.0

    _states = "_valve", "_turbine"
    _limited = 0

    def __post_init__(self):
        self._check(positive=("r_pu", "t1_s"), zero=("t2_s", "t3_s", "dt_pu"))
        if self.vmin_pu >= self.vmax_pu:
            raise ValueError("TGOV1: vmin_pu must be smaller than vmax_pu")
        if self.t2_s and not self.t3_s:
            raise ValueError("TGOV1: t3_s must be positive if t2_s is")

    @property
    def _seconds(self):
        return self.t1_s, self.t3_s

    @property
    def _limits(self):
        return self.vmin_pu, self.vmax_pu

    def _drives(self, reference, faster, states):
        valve, turbine = states
        return reference - faster / self.r_pu - valve, self._clip(valve) - turbine

    def _power(self, faster, states):
        valve, turbine = self._clip(states[0]), states[1]
        return turbine + (self.t2_s / self.t3_s if self.t3_s else 1.0) * (valve - turbine) - self.dt_pu * faster

    def _at_rest(self, faster, power):
        """Reference and states that give this power in steady state, at this deviation of the speed."""
        valve = power + self.dt_pu * faster
        return valve + faster / self.r_pu, [valve, valve]


class Generator(Model):
    """Synchronous machine with a linear core, a field winding, one damper in the d axis and one or two in the q axis.

    Its states are the currents of the stator in stationary coordinates, the flux linkages of
    the rotor, the speed, and the angle of the q axis in the frame that turns with the rated
    frequency, in per unit and radians. The voltage behind the subtransient reactances is a
    function of them, so the voltage of an open phase does not oscillate.

    A complex number holds a vector in the frame of the rotor: its share along the q axis
    minus j times that along the d axis.
    """

    terminals = "a", "b", "c"

    def __init__(self, *, rated_va, rated_v, frequency_hz, poles, ra, xl, d_axis, q_axis, inertia_s, damping_pu, x0,
                 exciter, governor, p_w, v_pu, angle_deg, hold_s, loose):
        """``d_axis``, ``q_axis``: synchronous, transient and subtransient reactance, then two open-circuit times.

        ``loose`` tells that nobody gave the power.
        """
        w0 = self._w0 = 2 * math.pi * frequency_hz
        self._va, self._line_v = rated_va, rated_v
        self._volts, self._amps = math.sqrt(2 / 3) * rated_v, math.sqrt(2 / 3) * rated_va / rated_v  # peak values
        self._rpm, self._nm = 120 * frequency_hz / poles, rated_va / (2 * w0 / poles)
        self._ra, self._xl, self._x0, self._twice_h, self._damping = ra, xl, x0, 2 * inertia_s, damping_pu

        # Leakage reactances and resistances of the windings of the rotor, see docs/synchronous_generator.md
        def leakage(before, after):
            return 1 / (1 / (after - xl) - 1 / (before - xl)) if after < before else math.inf

        (self._xd, xd1, self._xd2, td10, td20), (self._xq, xq1, self._xq2, tq10, tq20) = d_axis, q_axis
        self._xad, self._xaq = self._xd - xl, self._xq - xl
        self._xfd, self._x1d = leakage(self._xd, xd1), leakage(xd1, self._xd2)
        self._x1q, self._x2q = leakage(self._xq, xq1), leakage(xq1, self._xq2)
        self._rfd, self._r1d = (self._xad + self._xfd) / (w0 * td10), (xd1 - xl + self._x1d) / (w0 * td20)
        self._r1q = (self._xaq + self._x1q) / (w0 * tq10)
        self._r2q = (xq1 - xl + self._x2q) / (w0 * tq20) if tq20 else 0.0  # there may be no second damper

        self._exciter, self._governor, self._field_stop, self._valve_stop = exciter, governor, 0, 0
        self.p_w, self.v_pu, self.efd_pu = p_w, v_pu, None  # set-points as functions of time
        self._more_v = self._more_p = 0.0  # what the controls need above their set-points in steady state
        self._held, self._until, self._loose = hold_s > 0, hold_s, loose
        self._source_x = (self._xd2 + self._xq2) / 2
        # The source changes its frequency with its power like the governor, as far as its reactance allows
        self._droop = min(governor.r_pu if governor else math.inf, SWING * self._source_x / w0)
        self._seen = self._when = self._found = None

        names = "_alpha", "_beta", "_fd", "_1d", "_1q", "_2q", "_speed", "_delta"
        self._zero = len(names)
        names += ("_zero",) * (x0 is not None)
        self._exc = slice(len(names), len(names) + (len(exciter._states) if exciter else 0))
        self._gov = slice(self._exc.stop, self._exc.stop + (len(governor._states) if governor else 0))
        for control in (exciter, governor):
            names += control._states if control else ()
        self.states = {**dict.fromkeys(names, 0.0), "_speed": 1.0, "_delta": math.radians(angle_deg)}
        if not self._held:  # the machine turns without a load
            volts = v_pu(0.0)
            self.states.update(_fd=volts * (1 + self._xfd / self._xad), _1d=volts)
            self.states.update(zip(names[self._exc.start:], self.controls_at_rest(0.0, volts, volts, 0.0, 1.0)))

    # ------------------------------------------------------------------ windings
    # The simulation calls these functions several times per step. For so few values plain numbers beat arrays.
    def stator(self, t, x):
        """The states as numbers, the direction of the q axis, and the current that the machine delivers."""
        if x is not self._seen or t != self._when:
            values = x.tolist()
            turn = cmath.exp(1j * (self._w0 * t + values[7] - math.pi / 2))
            self._seen, self._when = x, t
            self._found = values, turn, complex(values[0], values[1]) * turn.conjugate()
        return self._found

    def voltage(self, v):
        """Space vector and zero sequence of the voltages in per unit."""
        a, b, c = v.tolist()
        return complex((2 * a - b - c) / 3, (b - c) / ROOT) / self._volts, (a + b + c) / (3 * self._volts)

    def currents(self, t, v, x):
        """Currents into the machine."""
        values, *_ = self.stator(t, x)
        alpha, beta = -self._amps * values[0], -self._amps * values[1] * ROOT / 2
        zero = 0.0 if self._x0 is None else -self._amps * values[self._zero]
        return alpha + zero, beta - alpha / 2 + zero, -beta - alpha / 2 + zero

    def derivatives(self, t, v, x):
        values, turn, i = self.stator(t, x)
        volts, zero = self.voltage(v)
        slopes = (self.source if self._held else self.machine)(t, values, turn, volts * turn.conjugate(), i)
        if self._x0 is not None:
            slopes.append(-self._w0 / self._x0 * (zero + self._ra * values[self._zero]))
        if self._held:  # the controls wait for the handover
            return slopes + [0.0] * (self._gov.stop - self._exc.start)
        if self._exciter:
            slopes += self._exciter._slopes(self.field(t, abs(volts), values), self._field_stop)
        if self._governor:
            slopes += self._governor._slopes(self.valve(t, values), self._valve_stop)
        return slopes

    def subtransient(self, values):
        """Flux linkages of both axes behind the subtransient reactances."""
        _, _, fd, d1, q1, q2 = values[:6]
        return ((self._xd2 - self._xl) * (fd / self._xfd + d1 / self._x1d),
                (self._xq2 - self._xl) * (q1 / self._x1q + q2 / self._x2q))

    def torque(self, d, q, i_d, i_q):
        return d * i_q - q * i_d + (self._xq2 - self._xd2) * i_d * i_q

    def machine(self, t, values, turn, u, i):
        """Slopes of the first eight states. u is the voltage in the frame of the rotor."""
        _, _, fd, d1, q1, q2, speed, _ = values[:8]
        w0, i_d, i_q = self._w0, -i.imag, i.real
        (d, q), part_d, part_q = self.subtransient(values), self._xd2 - self._xl, self._xq2 - self._xl
        gap_d, gap_q = d - part_d * i_d, q - part_q * i_q  # flux linkages across the air gap
        d_fd = w0 * self._rfd * (self.field_voltage(t, values) / self._xad - (fd - gap_d) / self._xfd)
        d_1d = w0 * self._r1d * (gap_d - d1) / self._x1d
        d_1q, d_2q = w0 * self._r1q * (gap_q - q1) / self._x1q, w0 * self._r2q * (gap_q - q2) / self._x2q
        # Voltage of the subtransient flux. What the terminals and the resistance leave of it changes the current
        behind = complex(speed * d + part_q / w0 * (d_1q / self._x1q + d_2q / self._x2q),
                         speed * q - part_d / w0 * (d_fd / self._xfd + d_1d / self._x1d))
        left = w0 * (behind - u - self._ra * i - 1j * speed * complex(self._xq2 * i_q, -self._xd2 * i_d))
        change = (complex(left.real / self._xq2, left.imag / self._xd2) + 1j * w0 * speed * i) * turn
        push = self.turbine(t, values) / max(speed, SLOWEST) - self._damping * (speed - 1)
        return [change.real, change.imag, d_fd, d_1d, d_1q, d_2q,
                (push - self.torque(d, q, i_d, i_q)) / self._twice_h, w0 * (speed - 1)]

    def source(self, t, values, turn, u, i):
        """The same while the generator is a source behind a reactance.

        Integral control brings the voltage of its terminals to the set-point, in the frame of
        the source. If the power is given, this frame turns until the source delivers it.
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
    def field(self, t, volts, values):
        """What drives the states of the exciter."""
        return self._exciter._drives(self.v_pu(t) + self._more_v, volts, values[self._exc])

    def valve(self, t, values):
        """What drives the states of the governor."""
        return self._governor._drives(self.p_w(t) / self._va + self._more_p, values[6] - 1, values[self._gov])

    def field_voltage(self, t, values):
        return self._exciter._clip(values[self._exc.stop - 1]) if self._exciter else self.efd_pu(t)

    def turbine(self, t, values):
        """Mechanical power in per unit."""
        if self._governor:
            return self._governor._power(values[6] - 1, values[self._gov])
        return self.p_w(t) / self._va + self._more_p

    def controls_at_rest(self, t, volts, efd, power, speed):
        """States of the exciter and the governor in steady state. The set-points keep their values."""
        states, reference = [], power
        if self._exciter:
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
        return states

    # -------------------------------------------------------------- steady state
    def driven(self, u, i, speed):
        """Torque with which the machine delivers the current i at the voltage u."""
        return ((u * i.conjugate()).real + self._ra * abs(i) ** 2) / speed

    def excited(self, u, i, speed, extra=0.0):
        """Angle from the voltage u to the q axis, field voltage, and the current in the frame of the rotor.

        ``extra`` is what the trapezoidal rule adds to the speed at the subtransient reactances.
        """
        behind = u + complex(self._ra, speed * self._xq + extra * self._xd2) * i
        angle = cmath.phase(behind) if behind else 0.0
        back = cmath.exp(-1j * angle)
        u, i = u * back, i * back
        return angle, (u.real + self._ra * i.real - extra * self._xq2 * i.imag) / speed - self._xd * i.imag, i

    def take_over(self, t, x, u, i, speed, torque):
        """Become the machine that is in steady state with these mean values. Return its states and its excitation.

        The currents go on without a jump.
        """
        values, *_ = self.stator(t, x)
        angle, efd, i = self.excited(u, i, speed)
        gap_d, gap_q = efd + self._xad * i.imag, -self._xaq * i.real
        power = speed * (torque + self._damping * (speed - 1))
        self._held, self._seen = False, None
        states = [*values[:2], gap_d + self._xfd / self._xad * efd, gap_d, gap_q, gap_q, speed, values[7] + angle,
                  *values[self._zero:self._exc.start]]
        return states + self.controls_at_rest(t, abs(u), efd, power, speed), efd, power

    def settle(self, u, i, second, zero, speed, extra):
        """Be the machine that delivers the current i at the voltage u in steady state. Return its states.

        All are space vectors at t = 0. ``second`` and ``zero`` are currents of the other sequences.
        """
        angle, efd, own = self.excited(u, i, speed, extra)
        i_d, i_q = -own.imag, own.real
        gap_d, gap_q = efd - self._xad * i_d, -self._xaq * i_q
        torque = efd * i_q + (self._xq - self._xd) * i_d * i_q
        power = speed * (torque + self._damping * (speed - 1))
        if self._loose:
            self.p_w = constant((u * i.conjugate()).real * self._va)
        self._held, self._seen, i = False, None, i + second
        states = [i.real, i.imag, gap_d + self._xfd / self._xad * efd, gap_d, gap_q, gap_q, speed, angle + math.pi / 2]
        return states + [zero] * (self._x0 is not None) + self.controls_at_rest(0.0, abs(u), efd, power, speed), (
            efd, power)

    # ------------------------------------------------------------------- results
    def outputs(self, t, v, x):
        values, turn, i = self.stator(t, x)
        volts, _ = self.voltage(v)
        u, speed, delta = volts * turn.conjugate(), values[6], values[7]
        if self._held:  # what a machine in steady state would have
            angle, efd, _ = self.excited(u, i, speed)
            delta, ifd, torque = delta + angle, efd, self.driven(u, i, speed)
            power = speed * torque
        else:
            (d, q), i_d, i_q = self.subtransient(values), -i.imag, i.real
            efd, power, torque = self.field_voltage(t, values), self.turbine(t, values), self.torque(d, q, i_d, i_q)
            ifd = self._xad / self._xfd * (values[2] - d + (self._xd2 - self._xl) * i_d)
        i_a, i_b, i_c = self.currents(t, v, x)
        v_a, v_b, v_c = v.tolist()
        return {"rpm": speed * self._rpm, "delta": math.degrees(delta), "v": self._line_v * abs(volts),
                "p": -(v_a * i_a + v_b * i_b + v_c * i_c),
                "q": -((v_b - v_c) * i_a + (v_c - v_a) * i_b + (v_a - v_b) * i_c) / ROOT,
                "efd": efd, "ifd": ifd, "torque": torque * self._nm, "pm": power * self._va}


class PlacedGenerator(Placed):
    """A generator and its place in a circuit."""

    def start(self, stepper, steps):
        return RunningGenerator(self, stepper.coupling, steps)


class GeneratorAtWork(Device):
    """A generator in steady state. It holds its power and its voltage."""

    forms = True

    def __init__(self, running):
        model = self.model = running.model
        super().__init__(running, running.data.nodes, running.data.back, model._volts, model._amps, model._w0)
        self.power = None if model._loose else model.p_w(0.0) / model._va
        self.droop = model._governor.r_pu if model._governor else None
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
        states, needs = self.model.settle(v, i, -(second * self.second).conjugate(), -(single * zero).real,
                                          field.w / self.w0, (field.rate - field.w) / self.w0)
        self.running.within_limits(*needs, "in steady state")
        return states


class RunningGenerator(Running):
    """A generator during a run."""

    def at_work(self):
        return GeneratorAtWork(self)

    def __init__(self, data, coupling, steps):
        super().__init__(data, coupling, steps)
        self.past = []  # of the source: time, voltage, current, speed and torque at the samples of the last cycle
        coupling.told = True  # its voltage is there at once, so the first step has to be a damped one

    def measure(self, now):
        super().measure(now)
        model, (v, x) = self.model, self.own(self.coupling.here)
        if model._held:
            self.collect(now, v, x)
            return
        values = x.tolist()
        if model._exciter:
            drives = model.field(now.t, abs(model.voltage(v)[0]), values)
            self.limit(model._exciter, "_field_stop", model._exc, values, drives)
        if model._governor:
            self.limit(model._governor, "_valve_stop", model._gov, values, model.valve(now.t, values))

    def limit(self, control, name, place, values, drives):
        """Let the limited state of a control rest at its limit, or let it go."""
        k, stop = place.start + control._limited, getattr(self.model, name)
        after = control._after(values[k], drives[control._limited], stop)
        if after != stop:
            setattr(self.model, name, after)
            self.coupling.jump(self.place.start + k, [control._clip(values[k])])

    def collect(self, now, v, x):
        """Keep the last cycle of the source. At the handover the machine begins with its mean values."""
        model, t, cycle = self.model, now.t, 2 * math.pi / self.model._w0
        values, turn, i = model.stator(t, x)
        u = model.voltage(v)[0] * turn.conjugate()
        self.past.append((t, u, i, values[6], model.driven(u, i, values[6])))
        while len(self.past) > 2 and self.past[1][0] < t - cycle:
            del self.past[0]
        if t < model._until - 1e-6 * now.dt:
            return
        states, efd, power = model.take_over(t, x, *self.means(t - cycle))
        self.within_limits(efd, power, f"at t = {t:g} s")
        self.coupling.jump(self.place.start, states)

    def within_limits(self, efd, power, when):
        """Raise an error if the exciter or the governor cannot give this."""
        model = self.model
        for control, value, what in ((model._exciter, efd, "field voltage"), (model._governor, power, "turbine power")):
            if control and abs(control._clip(value) - value) > BESIDE:
                low, high = control._limits
                raise ValueError(f"{self.data.name}: {when} the load needs a {what} of {value:.3g} per unit, "
                                 f"but {type(control).__name__} gives {low:g} to {high:g}")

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


def add(circuit, name, nodes, *, rated_va, rated_v, frequency_hz, poles, xd_pu, xq_pu, xd1_pu, xq1_pu, xd2_pu, xq2_pu,
        xl_pu, ra_pu, td10_s, tq10_s, td20_s, tq20_s, inertia_s, damping_pu, exciter, governor, p_w, v_pu, angle_deg,
        hold_s, neutral, x0_pu) -> None:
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
                td10_s=td10_s, td20_s=td20_s, tq10_s=tq10_s, tq20_s=tq20_s, inertia_s=inertia_s)
    data = {key: number(key, value) for key, value in data.items() if value is not None}
    for keys in ("xd_pu", "xd1_pu", "xd2_pu", "xl_pu"), ("xq_pu", "xq1_pu", "xq2_pu", "xl_pu"):
        keys = [key for key in keys if key in data]
        if any(data[one] <= data[two] for one, two in zip(keys, keys[1:])):
            raise ValueError(f"{name}: the reactances must satisfy {' > '.join(keys)}")
    d_axis = [data[key] for key in ("xd_pu", "xd1_pu", "xd2_pu", "td10_s", "td20_s")]
    if xq1_pu is None:  # the only damper has the subtransient data
        q_axis = [data["xq_pu"], data["xq2_pu"], data["xq2_pu"], data["tq20_s"], 0.0]
    else:
        q_axis = [data[key] for key in ("xq_pu", "xq1_pu", "xq2_pu", "tq10_s", "tq20_s")]
    for label, control, kind in (("exciter", exciter, SEXS), ("governor", governor, TGOV1)):
        if control is not None and not isinstance(control, kind):
            raise TypeError(f"{name}: {label} must be a qtransient.{kind.__name__} or None")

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
        inertia_s=data["inertia_s"], damping_pu=number("damping_pu", damping_pu, zero=True), x0=x0_pu, exciter=exciter,
        governor=governor, p_w=p_w, v_pu=as_waveform(v_pu), angle_deg=angle_deg, hold_s=hold_s, loose=loose)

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
        f"{int(poles)} poles" + "".join(f", {type(part).__name__}" for part in (exciter, governor) if part),
        frozenset(free), frozenset([*free, *labels]), currents)
    circuit._controlled[name] = PlacedGenerator(name, machine, nodes, (neutral or "0",) * 3, False, labels)
