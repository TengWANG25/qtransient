"""Single-phase induction motor with a run capacitor, such as that of an air conditioner.

:meth:`qtransient.Circuit.add_single_phase_motor` connects a :class:`SinglePhaseMotor`
between two nodes. It is a model like those that users write, see :mod:`qtransient.models`,
so the simulation solves its equations together with those of the network.

docs/single_phase_motor.md has the equations, the checks and the limits.
"""

from __future__ import annotations

import cmath
import inspect
import math
from collections import deque

import numpy as np

from .models import Model, Placed
from .motor import CREEP, LEAK, RunningMotor, speed_under_load
from .sources import as_waveform, constant

#: Time constant (s) with which the number of motors follows ``units``. Many motors never switch at the same instant.
SPREAD = 2e-3
#: Shaft angles over which a load that depends on the angle is averaged
TURN = 2 * math.pi * np.arange(72) / 72


def compressor_load(average_pu: float, pulsating: float = 0.57, pulses: int = 2):
    """Torque of a compressor, for ``load_pu`` of :meth:`qtransient.Circuit.add_single_phase_motor`.

    Parameters
    ----------
    average_pu : float
        Mean torque over a turn of the shaft at rated speed, in per unit.
    pulsating : float
        Share of it that the pistons cause. This part is a triangle over the angle of
        the shaft, between zero and twice its mean. The rest grows with the square of
        the speed.
    pulses : int
        Peaks per turn, for example one for each cylinder.

    The torque resists the rotation in either direction. At standstill it can hold the
    shaft but never turn it.

    >>> import qtransient as qt
    >>> load = qt.compressor_load(1.0, pulsating=0.6)
    >>> [round(load(0.0, 1.0, angle), 3) for angle in (0.0, 0.7853981633974483, 1.5707963267948966)]
    [0.4, 1.0, 1.6]
    """
    average_pu, pulsating = float(average_pu), float(pulsating)
    if not math.isfinite(average_pu) or average_pu < 0:
        raise ValueError("average_pu must be finite and not negative")
    if not 0 <= pulsating <= 1:
        raise ValueError("pulsating must lie between 0 and 1")
    if isinstance(pulses, bool) or pulses != int(pulses) or pulses < 1:
        raise ValueError("pulses must be a whole number, 1 or larger")
    steady, peak, turns = (1 - pulsating) * average_pu, 4 * pulsating * average_pu, pulses / (2 * math.pi)

    def load(t, speed, angle):
        part = angle * turns % 1.0
        return (steady * speed * speed + peak * min(part, 1.0 - part)) * math.tanh(speed / CREEP)

    return load


class SinglePhaseMotor(Model):
    """Motor with a main winding, an auxiliary winding with its run capacitor, and a cage. Linear core.

    The equations are in stationary coordinates and in per unit of the peak values. The
    main winding lies on the axis alpha. The auxiliary winding, with n times its turns,
    lies on the axis beta with the sign that makes the motor turn forward:

        d(flux_m)/dt = w0 (v - r_m i_m)
        d(flux_a)/dt = w0 (v - v_c - r_a i_a),    d(v_c)/dt = w0 x_c i_a
        d(flux_alpha)/dt = w0 (-speed flux_beta - r_r i_alpha)
        d(flux_beta)/dt = w0 (speed flux_alpha - r_r i_beta)
        2 H d(speed)/dt = torque - load,    torque = 2 (flux_beta i_alpha - flux_alpha i_beta)
    """

    states = {"_main": 0.0, "_auxiliary": 0.0, "_alpha": 0.0, "_beta": 0.0, "_capacitor": 0.0, "_speed": 0.0,
              "_angle": 0.0, "_count": 1.0}

    def __init__(self, *, rated_va, rated_v, frequency_hz, poles, ohms, leakages, core, turns, capacitor_x, inertia_s,
                 load_pu, units):
        """``ohms`` and ``leakages``: resistance and leakage reactance of main winding, auxiliary winding and cage."""
        self._w0, self._pairs = 2 * math.pi * frequency_hz, poles // 2
        self._volts, self._amps = math.sqrt(2) * rated_v, math.sqrt(2) * rated_va / rated_v  # peak values
        self._rpm, self._nm = 120 * frequency_hz / poles, rated_va / (self._w0 / self._pairs)
        self._r, self._x_c, self._twice_h = tuple(ohms), capacitor_x, 2 * inertia_s
        x_m, x_a, x_r = leakages
        # Reactances of the two axes: a stator winding and the cage. The auxiliary winding faces against beta.
        self._axes = (np.array([[x_m + core, core], [core, x_r + core]]),
                      np.array([[x_a + turns ** 2 * core, -turns * core], [-turns * core, x_r + core]]))
        self._per_x = tuple(value for x in self._axes for value in np.linalg.inv(x)[(0, 0, 1), (0, 1, 1)].tolist())
        self._held, self._until = False, 0.0  # whether the speed stays constant, and until when
        self.load_pu, self.units = load_pu, units
        self.states = {**self.states, "_count": float(units(0.0))}

    # The simulation calls these functions several times per step. For so few values plain numbers beat arrays.
    def amps(self, main, auxiliary, alpha, beta):
        """Currents of the main winding, the auxiliary winding and the cage from the flux linkages."""
        mm, mr, rr, aa, ar, ss = self._per_x
        return mm * main + mr * alpha, aa * auxiliary + ar * beta, mr * main + rr * alpha, ar * auxiliary + ss * beta

    def currents(self, t, v, x):
        main, auxiliary, alpha, beta, *_, count = x.tolist()
        i_m, i_a, _, _ = self.amps(main, auxiliary, alpha, beta)
        return count * self._amps * (i_m + i_a)

    def derivatives(self, t, v, x):
        main, auxiliary, alpha, beta, v_c, speed, angle, count = x.tolist()
        i_m, i_a, i_alpha, i_beta = self.amps(main, auxiliary, alpha, beta)
        (r_m, r_a, r_r), w0, v = self._r, self._w0, float(v) / self._volts
        torque = 2 * (beta * i_alpha - alpha * i_beta)
        return (w0 * (v - r_m * i_m), w0 * (v - v_c - r_a * i_a),
                w0 * (-speed * beta - r_r * i_alpha), w0 * (speed * alpha - r_r * i_beta), w0 * self._x_c * i_a,
                0.0 if self._held else (torque - self.load(t, speed, angle)) / self._twice_h,
                w0 * speed / self._pairs, (self.units(t) - count) / SPREAD)

    def load(self, t, speed, angle):
        """Torque of the load in per unit. A positive number resists the rotation in either direction."""
        load = self.load_pu
        if callable(load):
            return load(t, speed, angle)
        return load * math.tanh(speed / CREEP) if load > 0 else load

    def outputs(self, t, v, x):
        main, auxiliary, alpha, beta, v_c, speed, angle, _ = x.tolist()
        i_m, i_a, i_alpha, i_beta = self.amps(main, auxiliary, alpha, beta)
        # RunningSinglePhaseMotor fills in the first three, which need the last cycle
        return {"v": math.nan, "p": math.nan, "q": math.nan, "rpm": speed * self._rpm,
                "torque": 2 * (beta * i_alpha - alpha * i_beta) * self._nm,
                "load": self.load(t, speed, angle) * self._nm,
                "main": i_m * self._amps, "auxiliary": i_a * self._amps, "capacitor": v_c * self._volts}

    # -------------------------------------------------------------- steady state
    def steady_torque(self, speed):
        """Mean torque in per unit at rated voltage and a constant speed, from phasors (RMS)."""
        (main, auxiliary), (r_m, r_a, r_r) = self._axes, self._r
        z = np.zeros((4, 4), complex)  # main and auxiliary winding, then the cage along alpha and beta
        z[np.ix_((0, 2), (0, 2))], z[np.ix_((1, 3), (1, 3))] = 1j * main, 1j * auxiliary
        z[2, (1, 3)], z[3, (0, 2)] = speed * auxiliary[1], -speed * main[1]
        z += np.diag([r_m, r_a - 1j * self._x_c, r_r, r_r])
        i_m, i_a, i_alpha, i_beta = np.linalg.solve(z, [1, 1, 0, 0])
        alpha, beta = main[1] @ (i_m, i_alpha), auxiliary[1] @ (i_a, i_beta)
        return float((beta * i_alpha.conjugate() - alpha * i_beta.conjugate()).real)

    def mean_load(self, t, speed):
        """Torque of the load averaged over a turn of the shaft. At standstill it is what the motor has to overcome."""
        return sum(self.load(t, max(speed, 10 * CREEP), angle) for angle in TURN.tolist()) / len(TURN)

    def turn_from_the_start(self, speed, hold_s):
        """Start with this speed and keep it for ``hold_s`` seconds."""
        self.states = {**self.states, "_speed": speed}
        self._held, self._until = hold_s > 0, hold_s


class PlacedSinglePhaseMotor(Placed):
    """A motor and its place in a circuit."""

    def start(self, stepper, steps):
        return RunningSinglePhaseMotor(self, stepper.coupling, steps)


class RunningSinglePhaseMotor(RunningMotor):
    """A motor during a run. It measures voltage, active and reactive power over the last cycle."""

    def __init__(self, data, coupling, steps):
        super().__init__(data, coupling, steps)
        # Integrals of voltage and current times exp(-j w0 t), from the start to each sample of the last cycle
        self.sums, self.last = deque([(0.0, 0j, 0j)]), (0j, 0j)

    def measure(self, now):
        super().measure(now)
        model, t = self.model, now.t
        v, x = self.own(self.coupling.here)
        turn = cmath.exp(-1j * model._w0 * t)
        here = float(v) * turn, model.currents(t, v, x) * turn
        before, volts, amps = self.sums[-1]
        half = (t - before) / 2
        volts, amps = volts + half * (self.last[0] + here[0]), amps + half * (self.last[1] + here[1])
        self.last = here
        self.sums.append((t, volts, amps))
        cycle = 2 * math.pi / model._w0
        begin = t - cycle
        while len(self.sums) > 2 and self.sums[1][0] <= begin:
            self.sums.popleft()
        (t0, v0, i0), (t1, v1, i1) = self.sums[0], self.sums[1]
        share = min(max((begin - t0) / (t1 - t0), 0.0), 1.0) if t1 > t0 else 0.0
        # RMS values of the fundamental, as phasors
        scale = math.sqrt(2) / cycle
        volts, amps = scale * (volts - v0 - share * (v1 - v0)), scale * (amps - i0 - share * (i1 - i0))
        power = volts * amps.conjugate()
        self.samples[now.step, :3] = abs(volts), power.real, power.imag

    def settings(self):
        return ["load_pu", "units"]

    def set(self, name, value):
        if name == "units" and value < 0:
            raise ValueError(f"{self.data.name}.units must not be negative")
        setattr(self.model, name, constant(value) if name == "units" else value)


def add(circuit, name, nodes, *, rated_va, rated_v, frequency_hz, poles, main_r_pu, main_x_pu, auxiliary_r_pu,
        auxiliary_x_pu, turns, magnetizing_x_pu, rotor_r_pu, rotor_x_pu, capacitor_x_pu, inertia_s, load_pu, units,
        running, hold_s) -> None:
    """Connect a motor to a circuit. See Circuit.add_single_phase_motor."""
    from .circuit import Assembly, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    nodes = () if isinstance(nodes, str) else tuple("0" if is_ground(node) else node for node in nodes)
    if len(nodes) != 2 or nodes[0] == nodes[1] or not all(isinstance(node, str) and node for node in nodes):
        raise ValueError(f"{name}: give the names of two different nodes")

    def number(label, value, zero=False):
        value = float(value)
        if not math.isfinite(value) or value < 0 or (value == 0 and not zero):
            raise ValueError(f"{name}: {label} must be finite and {'not negative' if zero else 'positive'}")
        return value

    base = dict(rated_va=number("rated_va", rated_va), rated_v=number("rated_v", rated_v),
                frequency_hz=number("frequency_hz", frequency_hz))
    if isinstance(poles, bool) or poles != int(poles) or poles < 2 or poles % 2:
        raise ValueError(f"{name}: poles must be an even number, 2 or larger")
    ohms = (number("main_r_pu", main_r_pu, zero=True), number("auxiliary_r_pu", auxiliary_r_pu, zero=True),
            number("rotor_r_pu", rotor_r_pu))
    leakages = (number("main_x_pu", main_x_pu, zero=True), number("auxiliary_x_pu", auxiliary_x_pu, zero=True),
                number("rotor_x_pu", rotor_x_pu, zero=True))
    if leakages[2] == 0 and 0 in leakages[:2]:
        raise ValueError(f"{name}: rotor_x_pu or the leakage reactance of each stator winding must be positive")
    if callable(load_pu):
        try:
            inspect.signature(load_pu).bind(0.0, 1.0, 0.0)
        except TypeError:
            raise ValueError(f"{name}: load_pu must be a number or a function f(t, speed, angle)") from None
        except ValueError:  # a built-in function without a signature
            pass
    else:
        load_pu = float(load_pu)
        if not math.isfinite(load_pu):
            raise ValueError(f"{name}: load_pu must be a finite number or a function f(t, speed, angle)")
    motor = SinglePhaseMotor(
        **base, poles=int(poles), ohms=ohms, leakages=leakages, core=number("magnetizing_x_pu", magnetizing_x_pu),
        turns=number("turns", turns), capacitor_x=number("capacitor_x_pu", capacitor_x_pu),
        inertia_s=number("inertia_s", inertia_s), load_pu=load_pu, units=as_waveform(units))
    count = motor.states["_count"]
    if not math.isfinite(count) or count < 0:
        raise ValueError(f"{name}: units must be finite and not negative")
    hold_s = number("hold_s", hold_s, zero=True)
    if running:
        speed = float(running)
        if isinstance(running, (bool, np.bool_)):
            speed = speed_under_load(name, motor.steady_torque, lambda speed: motor.mean_load(hold_s, speed))
        if not math.isfinite(speed):
            raise ValueError(f"{name}: running must be True, False or a finite speed")
        motor.turn_from_the_start(speed, hold_s)

    free = {f"{name}:leak {k + 1}": node for k, node in enumerate(nodes) if node != "0"}
    leaks = frozenset(free)
    taken = circuit._names & {name, *leaks}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")
    for leak, node in free.items():
        circuit.add_resistor(leak, node, "0", LEAK * base["rated_v"] ** 2 / base["rated_va"] / max(count, 1.0))
    circuit._names.add(name)
    circuit._models[name] = Assembly(
        f"M {name:<8} {','.join(nodes)}  single-phase motor, {base['rated_va']:g} VA, {base['rated_v']:g} V, "
        f"{int(poles)} poles" + (f", {count:g} units" if count != 1 else ""), leaks, leaks, {})
    circuit._controlled[name] = PlacedSinglePhaseMotor(name, motor, nodes[:1], nodes[1:], True, (name,))
