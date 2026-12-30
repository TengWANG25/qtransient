"""Grid-forming inverter with an averaged bridge, its filter and its controls.

:meth:`qtransient.Circuit.add_grid_forming_inverter` puts the filter capacitors of the
inverter into the circuit and connects a :class:`GridForming` to the same nodes. It is a
model like those that users write, see :mod:`qtransient.models`, so the simulation solves
its equations together with those of the network and no control acts late.

The bridge is a voltage source behind the inductor of the filter. Droops set its
frequency and its voltage, as in the model REGFM_A1. Where the source would drive more
current than the limit allows, the bridge gives less voltage.

The bridge waits at the start of a run. Then :class:`RunningGridForming` lets it join the
voltage that it finds at its terminals, or build up one of its own.

docs/grid_forming.md has the equations, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math

from ._operating import Device
from .models import Model, Placed, Running
from .sources import as_waveform, constant

#: Share of the rated voltage from which the terminals count as live.
LIVE = 0.1
#: Time (s) at which the bridge starts in a run from rest.
START = 0.05
#: Time constant (s) with which the reactance grows until the current keeps its limit.
GROW = 5e-3
#: Resistance from the star point of the capacitors to ground, in per unit. It is the path to ground of an island
#: that has no other. Balanced voltages drive no current through it. A much larger one would magnify rounding errors.
LEAK = 1e4
ROOT = math.sqrt(3)


class GridForming(Model):
    """Controls and filter inductor of a grid-forming inverter.

    Its states are the current of the inductor in stationary coordinates, the angle of the
    source in the frame that turns with the rated frequency, the measured active and reactive
    power and voltage, the voltage of the source, and the share by which its reactance has
    grown. They are in per unit and radians.
    """

    _alternating = "_alpha", "_beta"

    def __init__(self, *, rated_va, rated_v, frequency_hz, p_w, q_var, v_pu, x, r, shunt, p_droop, q_droop, p_filter_s,
                 q_filter_s, voltage_filter_s, voltage_loop_s, limit, current_loop_s, start_s, rise_s, angle_deg, dc):
        self._va, self._line_v, self._w0 = rated_va, rated_v, 2 * math.pi * frequency_hz
        self._volts, self._amps = math.sqrt(2 / 3) * rated_v, math.sqrt(2 / 3) * rated_va / rated_v  # peak values
        self.p_w, self.q_var, self.v_pu = p_w, q_var, v_pu  # set-points as functions of time
        self._x, self._r, self._shunt = x, r, shunt
        self._p_droop, self._q_droop = p_droop, q_droop
        self._p_filter, self._q_filter, self._v_filter = p_filter_s, q_filter_s, voltage_filter_s
        self._v_loop, self._limit, self._quick = voltage_loop_s, limit, current_loop_s * self._w0 / x
        self._start, self._rise_s, self._angle, self._dc = start_s or 0.0, rise_s, math.radians(angle_deg), dc
        self._waits = bool(start_s)  # also in a run that begins in steady state
        if start_s is None:
            self._start = START
        self.terminals = ("a", "b", "c", "dc") if dc else ("a", "b", "c")
        self.states = dict.fromkeys(("_alpha", "_beta", "_delta", "_p", "_q", "_v", "_e", "_more"), 0.0)
        self._on, self._rising = False, 0.0  # whether the bridge works, and the slope of its voltage at the start
        self._seen = self._when = self._found = None

    # The simulation calls these functions several times per step. For so few values plain numbers beat arrays.
    def vector(self, v):
        """Space vector of the voltages at the terminals in per unit."""
        a, b, c = v[:3].tolist()
        return complex((2 * a - b - c) / 3, (b - c) / ROOT) / self._volts

    def bridge(self, t, v, x):
        """What the bridge does. Voltages and currents are in the frame of the source, only the slope is not."""
        if x is self._seen and t == self._when:  # the simulation asks for currents and slopes with the same x
            return self._found
        values = alpha, beta, delta, p, _, _, e, more = x.tolist()
        faster = self._p_droop * (self.p_w(t) / self._va - p) if self._on else 0.0
        turn = cmath.exp(1j * (self._w0 * t + delta - math.pi / 2))
        back, z = turn.conjugate(), complex(self._r, (1 + faster) * self._x)
        u, i = self.vector(v) * back, complex(alpha, beta) * back
        # A current controller with this reference gives the voltage of the source, unless the reference is too large
        reference = i + self._quick * (e - u - (1 + more) * z * i)
        size = abs(reference)
        if size > self._limit:
            reference *= self._limit / size
        given, share = u + z * i + (reference - i) / self._quick, 0j
        if self._dc:
            most, size = max(v[3].item(), 0.0) / (ROOT * self._volts), abs(given)
            share = given / max(size, most) if size else 0j  # of the largest voltage that the DC side allows
            given = share * most
        self._seen, self._when = x, t
        slope = self._w0 / self._x * (given - u - self._r * i) * turn
        self._found = values, faster, u, i, z, given, share, slope
        return self._found

    def currents(self, t, v, x):
        """Currents into the terminals, and into the DC side at plus."""
        if not self._on:
            return (0.0,) * len(self.terminals)
        alpha, beta = x[:2].tolist()
        alpha, beta = -self._amps * alpha, -self._amps * beta * ROOT / 2
        phases = alpha, beta - alpha / 2, -beta - alpha / 2
        if not self._dc:
            return phases
        _, _, _, i, _, _, share, _ = self.bridge(t, v, x)
        return *phases, ROOT / 2 * self._amps * (share * i.conjugate()).real

    def derivatives(self, t, v, x):
        if not self._on:
            return [0.0] * len(self.states)
        (_, _, _, p, q, seen, e, more), faster, u, i, z, given, _, slope = self.bridge(t, v, x)
        power = u * (i - self._shunt * u).conjugate()  # at the terminals, behind the capacitors
        # The control of the voltage sees what the terminals would have without any limit, so it does not wind up.
        # The sign lets it bring the voltage to zero.
        free = math.copysign(abs(u + e - given), e)
        error = self.v_pu(t) - self._q_droop * (q - self.q_var(t) / self._va) - seen
        needed = max(abs(e - u) / (abs(z) * self._limit) - 1, 0.0)
        return [slope.real, slope.imag, self._w0 * faster, (power.real - p) / self._p_filter,
                (power.imag - q) / self._q_filter, (free - seen) / self._v_filter,
                self._rising or error / self._v_loop, (needed - more) / GROW]

    def outputs(self, t, v, x):
        values, faster, u, i, _, given, share, _ = self.bridge(t, v, x)
        found = {"v": self._line_v * abs(u), "hz": (1 + faster) * self._w0 / (2 * math.pi),
                 "delta": math.degrees(values[2]), "id": self._amps * i.real, "iq": self._amps * i.imag,
                 "e": self._line_v * abs(given) if self._on else 0.0}
        return {**found, "m": abs(share) if self._on else 0.0} if self._dc else found

    def begin(self, t, u, angle):
        """States with which the bridge joins the voltage ``u`` at its terminals, or starts without any.

        Return them and the time until which its voltage rises, or None.
        """
        self._on, self._seen = True, None
        size, until = abs(u), None
        if size < LIVE:
            size, angle = 0.0, self._angle
            if self._rise_s:
                until = t + self._rise_s
                self._rising = self.v_pu(until) / self._rise_s
        e = size or (0.0 if until else self.v_pu(t))
        power = -self._shunt.conjugate() * size ** 2
        return [0.0, 0.0, angle, power.real, power.imag, size or e, e, 0.0], until


    def settle(self, u, i, second, e):
        """Be in steady state with the voltage e of the bridge, the voltage u and the current i. Return the states.

        All are space vectors at t = 0. ``second`` is a current of the negative sequence.
        """
        self._on, self._seen = True, None
        power, i = u * (i - self._shunt * u).conjugate(), i + second
        return [i.real, i.imag, cmath.phase(e) + math.pi / 2, power.real, power.imag, abs(u), abs(e), 0.0]


class PlacedGridForming(Placed):
    """A grid-forming inverter and its place in a circuit."""

    per_unit = True

    def start(self, stepper, steps):
        return RunningGridForming(self, stepper.coupling, steps)


class GridFormingAtWork(Device):
    """A grid-forming inverter in steady state. Its droops tie its power and its voltage."""

    forms = True

    def __init__(self, running):
        data, model = running.data, running.model
        super().__init__(running, data.nodes[:3], data.back[:3], model._volts, model._amps, model._w0)
        self.model = model
        self.power, self.droop = model.p_w(0.0) / model._va, model._p_droop
        self.reactive, self.level = model.q_var(0.0) / model._va, model.v_pu(0.0)
        self.angle = model._angle - math.pi / 2
        if model._dc:
            self.dc = data.nodes[3], data.back[3]

    def others(self, field):
        return 1 / complex(self.model._r, field.rate / self.w0 * self.model._x), 0j

    def mark(self, v, i, field):
        """The voltage of the bridge."""
        return v + complex(self.model._r, field.rate / self.w0 * self.model._x) * i

    def misses(self, v, i, u, field, more):
        power = v * (i - self.model._shunt * v).conjugate()
        droops = self.level - self.model._q_droop * (power.imag - self.part * self.reactive)
        e = self.mark(v, i, field)
        return (complex(self.wanted(field, more) - power.real, droops - abs(v)),
                (e * i.conjugate()).real / max(abs(e), u) if self.dc else 0.0)

    def begin(self, v, i, u, field, zero):
        model, e, line_v = self.model, self.mark(v, i, field), ROOT * self.volts
        if abs(i) > model._limit:
            raise ValueError(f"there is no steady state: {self.name!r} would need {abs(i):.3g} times its rated "
                             f"current, but it can give {model._limit:g} times")
        if self.dc and abs(e) > u:
            raise ValueError(f"there is no steady state: {self.name!r} needs a DC voltage of {line_v * abs(e):.4g} V, "
                             f"but it has {line_v * u:.4g} V")
        return model.settle(v, i, -(self.others(field)[0] * self.second).conjugate(), e)


class RunningGridForming(Running):
    """A grid-forming inverter during a run."""

    def at_work(self):
        return None if self.model._waits else GridFormingAtWork(self)

    def __init__(self, data, coupling, steps):
        super().__init__(data, coupling, steps)
        self.past = []  # time and voltage at the samples of the last cycle, while the bridge waits
        self.until = None  # time until which the voltage of the bridge rises
        self.out = [f"{data.name}.{phase}" for phase in "abc"]

    def outputs(self, t, v, x):
        return {"p": 0.0, "q": 0.0, **super().outputs(t, v, x)}  # measure() finds the power

    def measure(self, now):
        super().measure(now)
        model, (v, _) = self.model, self.own(self.coupling.here)
        # The power into the network, with the present current of the capacitors
        (a, b, c), (i_a, i_b, i_c) = v[:3].tolist(), (now.i(name) for name in self.out)
        self.samples[now.step, :2] = (a * i_a + b * i_b + c * i_c,
                                      ((b - c) * i_a + (c - a) * i_b + (a - b) * i_c) / ROOT)
        if not model._on:
            self.wait(now, v)
        elif self.until is not None and now.t >= self.until - 1e-6 * now.dt:
            model._rising, self.until, self.coupling.told = 0.0, None, True

    def wait(self, now, v):
        """Watch the terminals for a cycle. Start the bridge when it is time and the DC voltage is high enough."""
        model, t, cycle = self.model, now.t, 2 * math.pi / self.model._w0
        self.past.append((t, model.vector(v) * cmath.exp(-1j * (model._w0 * t - math.pi / 2))))
        while len(self.past) > 2 and self.past[1][0] < t - cycle:
            del self.past[0]
        if t < model._start - 1e-6 * now.dt:
            return
        # In this frame the voltage hardly turns. Half cycles leave out what a negative sequence adds.
        before, last = self.mean(t - cycle, t - cycle / 2), self.mean(t - cycle / 2, t)
        size, angle = abs(last), cmath.phase(last)
        if before:
            angle += cmath.phase(last * before.conjugate()) / 2
        if model._dc and v[3] < ROOT * model._volts * (size if size >= LIVE else model.v_pu(t + model._rise_s)):
            return
        states, self.until = model.begin(t, size, angle)
        self.coupling.jump(self.place, states)

    def mean(self, begin, end):
        """Mean voltage between two times, by the trapezoidal rule over the samples."""
        rows = [row for row in self.past if begin - 1e-9 <= row[0] <= end + 1e-9]
        if len(rows) < 2:
            return rows[0][1] if rows else 0j
        area = sum((t2 - t1) / 2 * (u1 + u2) for (t1, u1), (t2, u2) in zip(rows, rows[1:]))
        return area / (rows[-1][0] - rows[0][0])

    def settings(self):
        return ["p_w", "q_var", "v_pu"]

    def set(self, name, value):
        setattr(self.model, name, constant(value))


def add(circuit, name, nodes, *, rated_va, rated_v, frequency_hz, p_w, q_var, v_pu, dc, filter_x_pu, filter_r_pu,
        capacitor_pu, damping_pu, p_droop_pu, q_droop_pu, p_filter_s, q_filter_s, voltage_filter_s, voltage_loop_s,
        current_limit_pu, current_loop_s, start_s, rise_s, angle_deg) -> None:
    """Add the capacitors of the inverter and connect its model. See Circuit.add_grid_forming_inverter."""
    from .circuit import Assembly, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    phases = () if isinstance(nodes, str) else tuple(nodes)
    if len(phases) != 3 or not all(isinstance(node, str) and node for node in phases):
        raise ValueError(f"{name}: nodes needs three node names, for phases a, b and c")
    if len(set(phases)) < 3 or any(is_ground(node) for node in phases):
        raise ValueError(f"{name}: the three nodes must differ, and none of them can be ground")
    if dc is not None:
        dc = () if isinstance(dc, str) else tuple(dc)
        if len(dc) != 2 or not all(isinstance(node, str) and node for node in dc):
            raise ValueError(f"{name}: dc needs two node names, plus and minus")
        if dc[0] == dc[1] or all(map(is_ground, dc)):
            raise ValueError(f"{name}: plus and minus must be different nodes")

    def number(label, value, zero=False):
        value = float(value)
        if not math.isfinite(value) or value < 0 or (value == 0 and not zero):
            raise ValueError(f"{name}: {label} must be finite and {'not negative' if zero else 'positive'}")
        return value

    power, line_v = number("rated_va", rated_va), number("rated_v", rated_v)
    hertz, angle = number("frequency_hz", frequency_hz), float(angle_deg)
    b, damping = number("capacitor_pu", capacitor_pu), number("damping_pu", damping_pu, zero=True)
    if not math.isfinite(angle):
        raise ValueError(f"{name}: angle_deg must be finite")
    model = GridForming(
        rated_va=power, rated_v=line_v, frequency_hz=hertz, p_w=as_waveform(p_w), q_var=as_waveform(q_var),
        v_pu=as_waveform(v_pu), x=number("filter_x_pu", filter_x_pu), r=number("filter_r_pu", filter_r_pu, zero=True),
        shunt=1 / complex(damping, -1 / b), p_droop=number("p_droop_pu", p_droop_pu, zero=True),
        q_droop=number("q_droop_pu", q_droop_pu, zero=True), p_filter_s=number("p_filter_s", p_filter_s),
        q_filter_s=number("q_filter_s", q_filter_s), voltage_filter_s=number("voltage_filter_s", voltage_filter_s),
        voltage_loop_s=number("voltage_loop_s", voltage_loop_s), limit=number("current_limit_pu", current_limit_pu),
        current_loop_s=number("current_loop_s", current_loop_s),
        start_s=None if start_s is None else number("start_s", start_s, zero=True),
        rise_s=number("rise_s", rise_s, zero=True), angle_deg=angle, dc=dc is not None)

    ohm = line_v ** 2 / power
    farad, shunt = b / ohm / (2 * math.pi * hertz), "r" if damping else "c"  # what takes the current of the capacitor
    labels = tuple(f"{name}:{terminal}" for terminal in model.terminals)  # currents into the bridge
    inside = {f"{name}:leak", *(f"{name}:{kind}{phase}" for phase in "abc" for kind in {"c", shunt})}
    currents = {f"{name}.{phase}": [(f"{name}:{phase}", -1), (f"{name}:{shunt}{phase}", -1)] for phase in "abc"}
    if dc:
        currents[f"{name}.dc"] = [(f"{name}:dc", 1)]
    taken = circuit._names & {name, *labels, *inside, *currents}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")
    for phase, node in zip("abc", phases):
        if damping:
            circuit.add_resistor(f"{name}:r{phase}", node, f"{name}:c{phase}", damping * ohm)
        circuit.add_capacitor(f"{name}:c{phase}", f"{name}:c{phase}" if damping else node, f"{name}:s", farad)
    circuit.add_resistor(f"{name}:leak", f"{name}:s", "0", LEAK * ohm)
    circuit._names |= {name, *labels, *currents}
    circuit._models[name] = Assembly(
        f"G {name:<8} {','.join(phases)}  grid-forming inverter, {power / 1e6:g} MVA, {line_v:g} V, {hertz:g} Hz, "
        f"droop {100 * model._p_droop:g} %, at most {model._limit:g} times the rated current"
        + (f", DC side {dc[0]} -> {dc[1]}" if dc else ""),
        frozenset(inside), frozenset([*inside, *labels]), currents)
    circuit._controlled[name] = PlacedGridForming(
        name, model, (*phases, dc[0]) if dc else phases, ("0", "0", "0", dc[1]) if dc else ("0",) * 3, False, labels)
