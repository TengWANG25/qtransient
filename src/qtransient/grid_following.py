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

docs/grid_following.md has the equations, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from .sources import as_waveform

TURN = cmath.exp(2j * math.pi / 3)
BACK = TURN.conjugate()
#: Share of the rated voltage at which the inverter starts, with the angle that it finds then.
AWAKE = 0.01
#: The current references stop growing when the filtered voltage falls below this share of the rated one.
LOWEST = 0.1
#: A set-point that jumps at a sample is read this share of a step before or after it.
ASIDE = 1e-6


@dataclass(frozen=True)
class GridFollowing:
    """Data of one inverter in SI units. Voltages and currents are peak values of a phase."""

    name: str
    nodes: tuple
    volts: float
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

    def start(self, stepper, steps: int) -> "Running":
        """The controls of this inverter for one run."""
        return Running(self, stepper, steps)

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
        self.data, self.orders = data, stepper.orders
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

    @staticmethod
    def vector(x):
        """Space vector of three phase values. Its length is the peak value of a phase."""
        return 2 / 3 * (x[0] + x[1] * TURN + x[2] * BACK)

    def measure(self, now):
        """Read the sample and carry the phase-locked loop and the voltage filter to it."""
        v = self.vector([now.v(node) for node in self.data.nodes])
        i = self.vector([now.i(name) for name in self.sources])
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
        self.v, self.i = v * frame, i * frame
        power = 1.5 * v * out.conjugate()
        self.samples[now.step] = (power.real, power.imag, math.sqrt(1.5) * abs(v), self.omega / (2 * math.pi),
                                  self.i.real, self.i.imag, self.needed(self.after(now)))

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

    def needed(self, reference):
        """Voltage of the bridge between two phases: that at the terminals and that across the inductor."""
        if not self.awake:
            return 0.0
        data = self.data
        across = self.i * complex(data.ohm, self.omega * data.henry)
        across += data.henry / data.current_loop_s * (reference - self.i)
        return math.sqrt(1.5) * abs(self.v + across)

    def act(self, now):
        """Set the current for the next sample."""
        if not self.awake:
            return
        dt, first = now.dt, self.after(now)  # a control can have changed the set-points
        self.samples[now.step, -1] = self.needed(first)
        omega, level = self.omega, self.level
        if self.before is not None:
            omega, level = 1.5 * omega - 0.5 * self.before[0], 2 * level - self.before[1]
        last = self.reference(now.t + (1 - ASIDE) * dt, level)
        weights = self.current_lag
        i = weights[0] * self.i + weights[1] * first + weights[2] * last
        i *= cmath.exp(1j * (self.angle + dt * omega))
        for source, turn in zip(self.sources, (1, BACK, TURN)):
            now.source(source, (i * turn).real)


def add(circuit, name, nodes, *, rated_va, rated_v, frequency_hz, p_w, q_var, filter_x_pu, filter_r_pu, capacitor_pu,
        damping_pu, current_loop_s, pll_hz, voltage_filter_s, current_limit_pu, priority) -> None:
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
    taken = circuit._names & {name, *inside, *currents}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")

    for phase, node in zip("abc", phases):
        circuit.add_current_source(f"{name}:i{phase}", "0", node, 0.0)
        if damping:
            circuit.add_resistor(f"{name}:r{phase}", node, f"{name}:c{phase}", damping * ohm)
        circuit.add_capacitor(f"{name}:c{phase}", f"{name}:c{phase}" if damping else node, f"{name}:s", farad)
    circuit._names |= {name, *currents}
    circuit._models[name] = Assembly(
        f"G {name:<8} {','.join(phases)}  grid-following inverter, {power / 1e6:g} MVA, {line_v:g} V, "
        f"{omega / (2 * math.pi):g} Hz, at most {limit:g} times the rated current",
        frozenset(inside), frozenset(inside), currents)
    circuit._controlled[name] = GridFollowing(
        name=name, nodes=phases, volts=volts, omega=omega, ohm=r * ohm, henry=x * ohm / omega,
        shunt=1 / (damping * ohm + 1 / (1j * omega * farad)), current_loop_s=loop_s,
        pll_kp=math.sqrt(2) * bandwidth, pll_ki=bandwidth ** 2, voltage_filter_s=filter_s, limit=limit * amps,
        active_first=priority == "p", orders=orders)
