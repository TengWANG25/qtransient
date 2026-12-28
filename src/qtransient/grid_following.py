"""Grid-following inverter with an averaged bridge, its filter and its controls.

:meth:`qtransient.Circuit.add_grid_following_inverter` puts the filter capacitors
of the inverter and three current sources into the circuit. During a run
:class:`Running` sets the sources after every sample:

* A phase-locked loop follows the angle of the voltage at the terminals.
* The set-points of active and reactive power, divided by the filtered voltage,
  give the current references in the frame of this angle. Their magnitude is
  limited.
* PI controllers let the current of the filter inductor follow its references.

The current controllers feed the voltage at the terminals forward, decouple both
axes and cancel the pole of the inductor and its resistance. What is left is a
first-order lag between the references and the current. The voltage at the
terminals does not appear in it, only slow quantities do: the filtered voltage
and the frequency of the loop. So the current is known one step ahead, there is
no delay between the network and the controls, and the result stays second order
in the time step.

With a DC side one more current source takes the power of the bridge from there,
and the DC voltage limits what the bridge gives. :class:`OnDC` does both.

docs/grid_following.md and docs/battery.md have the equations, the checks and the
limits.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from ._operating import BACK, TURN, Device
from .sources import as_waveform

#: Share of the rated voltage at which the inverter starts, with the angle that it finds then.
AWAKE = 0.01
#: The current references stop growing when the filtered voltage falls below this share of the rated one.
LOWEST = 0.1
#: A set-point that jumps at a sample is read this share of a step before or after it.
ASIDE = 1e-6
#: Share of the largest bridge voltage that the current references use. The rest is for the current controllers.
HOLD = 0.98
#: Rounds in which a current and the bridge voltage that depends on it settle.
ROUNDS = 4
#: Share of a missing charge that the DC side pays back in one step.
REPAY = 0.25


@dataclass(frozen=True)
class GridFollowing:
    """Data of one inverter in SI units. Voltages and currents are peak values of a phase."""

    name: str
    nodes: tuple
    volts: float
    amps: float
    omega: float
    ohm: float  # filter inductor
    henry: float
    shunt: complex  # admittance of the capacitor and its damping resistor at the rated frequency
    current_loop_s: float
    pll_kp: float  # rad/s and rad/s^2 per unit of voltage
    pll_ki: float
    voltage_filter_s: float
    limit: float
    active_first: bool
    orders: dict  # name of a set-point -> waveform
    dc: tuple | None = None  # nodes of the DC side, plus and minus. Without them it is stiff

    def start(self, stepper, steps: int) -> "Running":
        """The controls of this inverter for one run."""
        return (OnDC if self.dc else Running)(self, stepper, steps)

    def reference(self, p, q, volts):
        """Reference d + jq of the inductor current for these set-points and this filtered voltage.

        It contains the current of the capacitor, so that P and Q hold at the terminals.
        """
        volts = max(volts, LOWEST * self.volts)
        wanted = 2 / 3 * complex(p, -q) / volts + self.shunt * volts
        first, second = (wanted.real, wanted.imag) if self.active_first else (wanted.imag, wanted.real)
        first = min(max(first, -self.limit), self.limit)
        room = math.sqrt(self.limit ** 2 - first ** 2)
        second = min(max(second, -room), room)
        return complex(first, second) if self.active_first else complex(second, first)

    def within(self, i, volts, most):
        """The same reference with only as much reactive current as a bridge voltage of at most ``most`` can hold.

        In steady state the bridge gives volts + Z i, so these references lie in a circle around -volts / Z.
        """
        z = complex(self.ohm, self.omega * self.henry)
        centre = -max(volts, LOWEST * self.volts) / z
        lowest = centre.imag - math.sqrt(max((most / abs(z)) ** 2 - (i.real - centre.real) ** 2, 0.0))
        if i.imag >= lowest:
            return i
        q = min(lowest, self.limit)
        room = math.sqrt(self.limit ** 2 - q ** 2)
        return complex(min(max(i.real, -room), room), q)


def _lag(dt, time_constant):
    """Weights of a first-order lag for its old output and for its input at both ends of a step.

    They are exact if the input moves in a straight line.
    """
    kept = math.exp(-dt / time_constant)
    mean = -math.expm1(-dt / time_constant) * time_constant / dt
    return kept, mean - kept, 1 - mean


class Running:
    """The controls of one inverter during a run. ``v`` and ``i`` are d + jq in the frame of the loop."""

    SIGNALS = ("p", "q", "v", "hz", "id", "iq", "e")

    def __init__(self, data, stepper, steps):
        self.data, self.stepper, self.orders = data, stepper, stepper.orders
        self.p, self.q = data.orders  # names of the set-points
        self.sources = [f"{data.name}:i{phase}" for phase in "abc"]
        self.out = [f"{data.name}.{phase}" for phase in "abc"]
        self.orders.update(data.orders)
        self.samples = np.zeros((steps + 1, len(self.SIGNALS)))
        self.current_lag = _lag(stepper.dt, data.current_loop_s)
        self.voltage_lag = _lag(stepper.dt, data.voltage_filter_s)
        self.awake = False
        self.angle, self.omega, self.drift = 0.0, data.omega, 0.0  # the loop: angle, frequency, integral
        self.level = 0.0  # the filtered voltage
        self.v = self.i = 0j
        self.before = None  # frequency and filtered voltage at the previous sample

    def signals(self):
        """Names and values of what it measured, one value per sample."""
        return [(f"{self.data.name}.{signal}", self.samples[:, k].copy()) for k, signal in enumerate(self.SIGNALS)]

    def at_work(self):
        return GridFollowingAtWork(self)

    def steady(self, level, i, omega, volts, part=1.0):
        """Current that the controls reach from i at this filtered voltage, and the DC current.

        ``part`` is the share of the powers that they get.
        """
        return self.data.reference(part * self.orders[self.p](0.0), part * self.orders[self.q](0.0), level), 0.0

    def settle(self, v, i, omega, volts):
        """Be in steady state one step before the first sample. v and i are space vectors at t = 0."""
        self.awake, self.level, self.angle = True, abs(v), cmath.phase(v) - omega * self.stepper.dt
        self.omega, self.drift = omega, omega - self.data.omega
        self.v, self.i = complex(self.level), i * cmath.exp(-1j * cmath.phase(v))
        for source, turn in zip(self.sources, (1, BACK, TURN)):
            self.stepper.preset(source, (i * turn).real)

    @staticmethod
    def vector(x):
        """Space vector of three phase values. Its length is the peak value of a phase."""
        return 2 / 3 * (x[0] + x[1] * TURN + x[2] * BACK)

    def measure(self, now):
        """Read the sample and carry the phase-locked loop and the voltage filter to it."""
        v = self.vector([now.v(node) for node in self.data.nodes])
        out = self.vector([now.i(name) for name in self.out])
        if self.awake:
            self.before = self.omega, self.level
            self.follow(v, now.dt / 2)
            kept, first, last = self.voltage_lag
            self.level = (kept * self.level + first * self.v.real
                          + last * (v * cmath.exp(-1j * self.angle)).real)
        elif abs(v) > AWAKE * self.data.volts:
            self.awake, self.angle, self.level = True, cmath.phase(v), abs(v)
        frame = cmath.exp(-1j * self.angle)
        self.v = v * frame
        self.i = self.current(now, frame)
        power = 1.5 * v * out.conjugate()
        self.samples[now.step, :6] = (power.real, power.imag, math.sqrt(1.5) * abs(v),
                                      self.omega / (2 * math.pi), self.i.real, self.i.imag)
        self.drive(now, self.after(now))

    def current(self, now, frame):
        """Current of the filter inductor. It is what the sources give."""
        return self.vector([now.i(name) for name in self.sources]) * frame

    def follow(self, v, h):
        """Trapezoidal step of the phase-locked loop. The new angle solves one scalar equation."""
        data = self.data
        base = self.angle + h * (self.omega + data.omega + self.drift + h * data.pll_ki * self.v.imag / data.volts)
        gain = h * (data.pll_kp + h * data.pll_ki) / data.volts
        angle = self.angle + 2 * h * self.omega
        for _ in range(3):  # Newton's method
            turned = v * cmath.exp(-1j * angle)
            angle -= (angle - base - gain * turned.imag) / (1 + gain * turned.real)
        across = (v * cmath.exp(-1j * angle)).imag / data.volts
        self.drift += h * data.pll_ki * (self.v.imag / data.volts + across)
        self.angle, self.omega = angle, data.omega + self.drift + data.pll_kp * across

    def reference(self, t, level):
        return self.data.reference(self.orders[self.p](t), self.orders[self.q](t), level)

    def after(self, now):
        """Current reference right after this sample."""
        return self.reference(now.t + ASIDE * now.dt, self.level)

    def wanted(self, reference, v, i, omega):
        """Voltage that the current controllers ask of the bridge: at the terminals and across the inductor."""
        data = self.data
        across = i * complex(data.ohm, omega * data.henry)
        across += data.henry / data.current_loop_s * (reference - i)
        return v + across

    def drive(self, now, reference):
        """Save the voltage of the bridge between two phases, right after this sample."""
        if self.awake:
            self.samples[now.step, 6] = math.sqrt(1.5) * abs(self.wanted(reference, self.v, self.i, self.omega))

    def act(self, now):
        """Set the current for the next sample."""
        if not self.awake:
            return
        dt, first = now.dt, self.after(now)  # a control can have changed the set-points
        self.drive(now, first)
        omega, level = self.omega, self.level
        if self.before is not None:
            omega, level = 1.5 * omega - 0.5 * self.before[0], 2 * level - self.before[1]
        last = self.reference(now.t + (1 - ASIDE) * dt, level)
        weights = self.current_lag
        self.inject(now, weights[0] * self.i + weights[1] * first + weights[2] * last, omega)

    def inject(self, now, i, omega):
        """Let the sources reach the current i at the next sample. The frame turns with omega until then."""
        i *= cmath.exp(1j * (self.angle + now.dt * omega))
        for source, turn in zip(self.sources, (1, BACK, TURN)):
            now.source(source, (i * turn).real)


class GridFollowingAtWork(Device):
    """A grid-following inverter in steady state. Its current follows from the voltage."""

    def __init__(self, running):
        data = running.data
        super().__init__(running, data.nodes, ("0",) * 3, data.volts, data.amps, data.omega)
        self.dc = data.dc

    def sleeps(self, v, u):
        return u < abs(v)

    def guess(self, v):
        orders, names = self.running.orders, (self.running.p, self.running.q)
        p, q = (self.part * orders[name](0.0) for name in names)
        return self.running.data.reference(p, q, abs(v) * self.volts) / self.amps * v / abs(v)

    def misses(self, v, i, u, field, more):
        size = abs(v)
        if size <= AWAKE:
            return i, 0.0
        turn = v / size
        reached, taken = self.running.steady(size * self.volts, i * self.amps * turn.conjugate(), field.w,
                                             math.sqrt(3) * self.volts * u, self.part)
        return i - reached * turn / self.amps, taken / (math.sqrt(0.75) * self.amps)

    def begin(self, v, i, u, field, zero):
        if abs(v) > AWAKE:
            self.running.settle(v * self.volts, i * self.amps, field.w, math.sqrt(3) * self.volts * u)


class OnDC(Running):
    """The same controls on a bridge that takes its power from a DC side.

    The DC voltage limits the voltage of the bridge. Where the controllers ask for
    more, the bridge gives the largest voltage in the same direction. Then the
    integral parts of the controllers follow the reference that this voltage can
    still reach, so they do not wind up. The current remains a first-order lag, now
    behind that reference.

    It depends on the voltages at the same instant. So the current of the inductor
    is carried here from sample to sample, with the voltages measured at both ends.
    The sources in the network give a prediction of it, from voltages extrapolated
    to the next sample. The source on the DC side predicts the current that gives
    the power of the bridge, and pays back the charge that was missing before.
    """

    SIGNALS = (*Running.SIGNALS, "m")

    def __init__(self, data, stepper, steps):
        super().__init__(data, stepper, steps)
        self.feed = f"{data.name}:dc"  # the source on the DC side
        self.on = False  # whether the bridge works
        self.volts = 0.0  # DC voltage
        self.reachable = self.ahead = 0j  # reference that the current follows, and the current predicted
        self.past = None  # voltages at the terminals and of the DC side at the sample before
        self.part = None  # share of the last step that was over when the network changed, None if it did not
        self.drawn = self.given = 0.0  # DC current of the bridge and of the source after the last sample
        self.owed = 0.0  # their difference, added up over the steps

    def measure(self, now):
        """Read the sample and carry the loop, the filter and the current to it."""
        self.past, self.volts = (self.v, self.volts), now.vdiff(*self.data.dc)
        part = 1 - (now.t - self.stepper.changed) / now.dt
        self.part = max(part, 0.0) if part > -ASIDE else None
        if self.part is not None and self.awake:
            self.jump(now)
        super().measure(now)
        if self.part is not None:
            self.past = self.before = None  # no slope across a jump
        if self.awake and not self.on:
            self.on = self.volts >= math.sqrt(3) * abs(self.v)

    def jump(self, now):
        """Move the start of the last step behind the change of the network.

        The voltage at the terminals jumped then. The trapezoidal rule finds the
        right mean of the step if its start value takes the jump into account.
        """
        data = self.data
        v = self.vector([now.v(node) for node in data.nodes])
        v *= cmath.exp(-1j * (self.angle + now.dt * self.omega))
        self.v = v + 2 * self.part * (self.v - v)
        self.omega = data.omega + self.drift + data.pll_kp * self.v.imag / data.volts

    def steady(self, level, i, omega, volts, part=1.0):
        reference = self.within(super().steady(level, i, omega, volts, part)[0], level, volts)
        share, reachable = self.bridge(reference, level, i, omega, volts)
        return reachable, self.draw(share, i)

    def settle(self, v, i, omega, volts):
        super().settle(v, i, omega, volts)
        self.on, self.volts, self.reachable = True, volts, self.i
        self.ahead, self.drawn = self.i, self.steady(self.level, self.i, omega, volts)[1]
        self.given = self.drawn
        self.stepper.preset(self.feed, self.drawn)

    def reference(self, t, level, volts=None):
        return self.within(super().reference(t, level), level, self.volts if volts is None else volts)

    def within(self, reference, level, volts):
        return self.data.within(reference, level, HOLD * max(volts, 0.0) / math.sqrt(3))

    def bridge(self, reference, v, i, omega, volts):
        """Share of the largest voltage that the bridge gives, as d + jq, and the reference that it can reach."""
        wanted, most = self.wanted(reference, v, i, omega), max(volts, 0.0) / math.sqrt(3)
        size = abs(wanted)
        if size <= most:
            return wanted / most if size else 0j, reference
        share = wanted / size
        return share, reference + self.data.current_loop_s / self.data.henry * (share * most - wanted)

    @staticmethod
    def draw(share, i):
        """DC current at which the DC side gives the power of the bridge."""
        return math.sqrt(0.75) * (share * i.conjugate()).real

    def current(self, now, frame):
        """Carry the current through the last step, and count the charge that the DC side still has to give."""
        if not self.on:
            return 0j
        kept, first, last = self.current_lag
        part = 0.5
        if self.part is not None:
            part = self.part
            first, last = 2 * part * first, last + (1 - 2 * part) * first
        start, i = kept * self.i + first * self.reachable, self.ahead
        reference = self.reference(max(now.t - ASIDE * now.dt, 0.0), self.level)
        for _ in range(ROUNDS):
            share, reachable = self.bridge(reference, self.v, i, self.omega, self.volts)
            i = start + last * reachable
        before, self.given = self.given, now.i(self.feed)
        self.owed += part * self.drawn + (1 - part) * self.draw(share, i) - (before + self.given) / 2
        return i

    def drive(self, now, reference):
        """Find what the bridge gives right after this sample."""
        if self.on:
            share, self.reachable = self.bridge(reference, self.v, self.i, self.omega, self.volts)
            self.drawn = self.draw(share, self.i)
            self.samples[now.step, 6:] = math.sqrt(0.5) * max(self.volts, 0.0) * abs(share), abs(share)

    def act(self, now):
        """Set the currents of both sides for the next sample."""
        if not self.on:
            return
        self.drive(now, self.after(now))  # a control can have changed the set-points
        omega, turning, level, v, volts = self.omega, self.omega, self.level, self.v, self.volts
        if self.before is not None:
            omega, turning = 2 * omega - self.before[0], 1.5 * omega - 0.5 * self.before[0]
            level, v, volts = 2 * level - self.before[1], 2 * v - self.past[0], 2 * volts - self.past[1]
        reference = self.reference(now.t + (1 - ASIDE) * now.dt, level, volts)
        kept, first, last = self.current_lag
        start, i = kept * self.i + first * self.reachable, self.i
        for _ in range(ROUNDS):
            share, reachable = self.bridge(reference, v, i, omega, volts)
            i = start + last * reachable
        self.ahead = i
        self.inject(now, i, turning)
        now.source(self.feed, self.draw(share, i) + REPAY * self.owed)


def add(circuit, name, nodes, *, rated_va, rated_v, frequency_hz, p_w, q_var, dc, filter_x_pu, filter_r_pu,
        capacitor_pu, damping_pu, current_loop_s, pll_hz, voltage_filter_s, current_limit_pu, priority) -> None:
    """Add the sources and capacitors of the inverter and keep the data of its controls.

    See Circuit.add_grid_following_inverter.
    """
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

    def number(label, value, strict=True):
        value = float(value)
        if not math.isfinite(value) or value < 0 or (strict and value == 0):
            raise ValueError(f"{name}: {label} must be finite and {'positive' if strict else 'not negative'}")
        return value

    power, line_v = number("rated_va", rated_va), number("rated_v", rated_v)
    omega = 2 * math.pi * number("frequency_hz", frequency_hz)
    x, r = number("filter_x_pu", filter_x_pu), number("filter_r_pu", filter_r_pu, strict=False)
    b, damping = number("capacitor_pu", capacitor_pu), number("damping_pu", damping_pu, strict=False)
    loop_s, bandwidth = number("current_loop_s", current_loop_s), 2 * math.pi * number("pll_hz", pll_hz)
    filter_s, limit = number("voltage_filter_s", voltage_filter_s), number("current_limit_pu", current_limit_pu)
    if priority not in ("p", "q"):
        raise ValueError(f"{name}: priority must be 'p' or 'q', not {priority!r}")
    orders = {f"{name}.p": as_waveform(p_w), f"{name}.q": as_waveform(q_var)}

    volts, amps = math.sqrt(2 / 3) * line_v, math.sqrt(2 / 3) * power / line_v
    ohm = volts / amps
    farad = b / ohm / omega
    shunt = "r" if damping else "c"  # the element that takes the current of the capacitor from the terminal
    inside = {f"{name}:{kind}{phase}" for phase in "abc" for kind in {"i", "c", shunt}}
    currents = {f"{name}.{phase}": [(f"{name}:i{phase}", 1), (f"{name}:{shunt}{phase}", -1)] for phase in "abc"}
    if dc:
        inside.add(f"{name}:dc")
        currents[f"{name}.dc"] = [(f"{name}:dc", 1)]
    taken = circuit._names & {name, *inside, *currents}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")

    for phase, node in zip("abc", phases):
        circuit.add_current_source(f"{name}:i{phase}", "0", node, 0.0)
        if damping:
            circuit.add_resistor(f"{name}:r{phase}", node, f"{name}:c{phase}", damping * ohm)
        circuit.add_capacitor(f"{name}:c{phase}", f"{name}:c{phase}" if damping else node, f"{name}:s", farad)
    if dc:
        circuit.add_current_source(f"{name}:dc", *dc, 0.0)
    circuit._names |= {name, *currents}
    circuit._models[name] = Assembly(
        f"G {name:<8} {','.join(phases)}  grid-following inverter, {power / 1e6:g} MVA, {line_v:g} V, "
        f"{omega / (2 * math.pi):g} Hz, at most {limit:g} times the rated current"
        + (f", DC side {dc[0]} -> {dc[1]}" if dc else ""),
        frozenset(inside), frozenset(inside), currents)
    circuit._controlled[name] = GridFollowing(
        name=name, nodes=phases, volts=volts, amps=amps, omega=omega, ohm=r * ohm, henry=x * ohm / omega,
        shunt=1 / (damping * ohm + 1 / (1j * omega * farad)), current_loop_s=loop_s,
        pll_kp=math.sqrt(2) * bandwidth, pll_ki=bandwidth ** 2, voltage_filter_s=filter_s, limit=limit * amps,
        active_first=priority == "p", orders=orders, dc=dc)
