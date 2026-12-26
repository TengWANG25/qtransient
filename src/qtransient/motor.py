"""Squirrel-cage induction motor.

:meth:`qtransient.Circuit.add_induction_motor` connects a :class:`Motor` to three
nodes. It is a model like those that users write, see :mod:`qtransient.models`, so
the simulation solves its equations together with those of the network.

docs/induction_motor.md has the equations, the checks and the limits.
"""

from __future__ import annotations

import math

import numpy as np

from .models import Model, Placed, Running

#: Below about this speed, in per unit, a constant load torque fades. So it can hold the shaft but never turn it.
CREEP = 1e-3
#: Resistance from each terminal to ground, in per unit. It is the path to ground of a motor behind an open breaker.
LEAK = 1e6
#: With running=True the flux of the cages settles at least with this time constant (s) while the speed is held.
SETTLE = 10e-3
ROOT = math.sqrt(3)


def speed_under_load(name, torque, load):
    """Speed at which the steady torque of a motor equals that of its load, both given as functions of the speed."""
    def surplus(speed):
        return torque(speed) - load(speed)

    side = -1 if surplus(1.0) < 0 else 1  # a motor turns below the synchronous speed, a generator above it
    slips = np.geomspace(1e-6, 1.0, 400)
    near = 1.0
    for far in 1 + side * slips:
        if side * surplus(far) <= 0:
            break
        near = far
    else:
        most = max(abs(torque(speed)) for speed in 1 + side * slips)
        raise ValueError(f"{name}: at rated voltage the motor cannot carry this load. Its largest torque is "
                         f"{most:.3g} per unit")
    for _ in range(80):
        middle = (near + far) / 2
        near, far = (middle, far) if side * surplus(middle) > 0 else (near, middle)
    return float(far)


class Motor(Model):
    """Motor with a linear core and one or two cages, in stationary coordinates.

    With the flux linkages and currents of the stator (s) and of each cage (k) as space
    vectors in per unit, the equations are

        d(flux_s)/dt = w0 (v - r_s i_s)
        d(flux_k)/dt = w0 (j speed flux_k - r_k i_k)
        2 H d(speed)/dt = torque - load,    torque = Im(conj(flux_s) i_s)

    where w0 is the rated angular frequency and H the inertia constant in seconds.
    """

    terminals = "a", "b", "c"
    states = {"_stator_alpha": 0.0, "_stator_beta": 0.0, "_cage1_alpha": 0.0, "_cage1_beta": 0.0,
              "_cage2_alpha": 0.0, "_cage2_beta": 0.0, "_speed": 0.0}

    def __init__(self, *, rated_va, rated_v, frequency_hz, poles, ohms, reactances, inertia_s, load_pu):
        """``ohms`` and ``reactances``: resistances of the stator and the cages, and the matrix of their reactances."""
        self._w0 = 2 * math.pi * frequency_hz
        self._volts, self._amps = math.sqrt(2 / 3) * rated_v, math.sqrt(2 / 3) * rated_va / rated_v  # peak values
        self._rpm, self._nm = 120 * frequency_hz / poles, rated_va / (2 * self._w0 / poles)
        self._ohms, self._x = list(ohms), np.array(reactances)
        self._twice_h = 2 * inertia_s
        self._held, self._until = False, 0.0  # whether the speed stays constant, and until when
        self._hurry = 1.0  # how many times faster than in reality the flux of the cages settles until then
        self.load_pu = load_pu
        # Currents from flux linkages. The second cage of a motor with one cage carries no current.
        size = len(self._ohms)
        per_x = np.zeros((3, 3))
        per_x[:size, :size] = np.linalg.inv(self._x)
        self._per_x, self._r = per_x.tolist(), [*self._ohms, 0.0][:3]

    # The simulation calls these functions several times per step. For so few values plain numbers beat arrays.
    def currents(self, t, v, x):
        s_a, s_b, c_a, c_b, d_a, d_b, _ = x.tolist()
        own, first, second = self._per_x[0]
        alpha = self._amps * (own * s_a + first * c_a + second * d_a)
        beta = self._amps * (own * s_b + first * c_b + second * d_b) * ROOT / 2
        return alpha, beta - alpha / 2, -beta - alpha / 2

    def derivatives(self, t, v, x):
        s_a, s_b, c_a, c_b, d_a, d_b, speed = x.tolist()
        (ss, sc, sd), (_, cc, cd), (_, _, dd) = self._per_x
        r_s, r_c, r_d = self._r
        v_a, v_b, v_c = v.tolist()
        i_a, i_b = ss * s_a + sc * c_a + sd * d_a, ss * s_b + sc * c_b + sd * d_b
        w0, turn = self._w0, speed
        if self._held:
            # In steady state the flux of a cage turns with the field. Only its way to there becomes faster
            r_c, r_d, turn = self._hurry * r_c, self._hurry * r_d, 1 + self._hurry * (speed - 1)
        return (w0 * ((2 * v_a - v_b - v_c) / (3 * self._volts) - r_s * i_a),
                w0 * ((v_b - v_c) / (ROOT * self._volts) - r_s * i_b),
                w0 * (-turn * c_b - r_c * (sc * s_a + cc * c_a + cd * d_a)),
                w0 * (turn * c_a - r_c * (sc * s_b + cc * c_b + cd * d_b)),
                w0 * (-turn * d_b - r_d * (sd * s_a + cd * c_a + dd * d_a)),
                w0 * (turn * d_a - r_d * (sd * s_b + cd * c_b + dd * d_b)),
                0.0 if self._held else (s_a * i_b - s_b * i_a - self.load(t, speed)) / self._twice_h)

    def load(self, t, speed):
        """Torque of the load in per unit. A positive number resists the rotation in either direction."""
        load = self.load_pu
        if callable(load):
            return load(t, speed)
        return load * math.tanh(speed / CREEP) if load > 0 else load

    def outputs(self, t, v, x):
        i_a, i_b, i_c = self.currents(t, v, x)
        v_a, v_b, v_c = v.tolist()
        s_a, s_b, *_, speed = x.tolist()
        return {"rpm": speed * self._rpm, "load": self.load(t, speed) * self._nm,
                "torque": (s_a * (i_b - i_c) / ROOT - s_b * i_a) / self._amps * self._nm,
                "p": v_a * i_a + v_b * i_b + v_c * i_c,
                "q": ((v_b - v_c) * i_a + (v_c - v_a) * i_b + (v_a - v_b) * i_c) / ROOT}

    # -------------------------------------------------------------- steady state
    def steady_torque(self, speed):
        """Torque in per unit at rated voltage and a constant speed, from the equivalent circuit."""
        slip = 1 - speed
        if slip == 0:
            return 0.0
        ohms = [self._ohms[0], *(r / slip for r in self._ohms[1:])]
        amps = np.linalg.solve(np.diag(ohms) + 1j * self._x, np.eye(len(ohms))[0])
        return float(np.dot(ohms[1:], np.abs(amps[1:]) ** 2))

    def turn_from_the_start(self, speed, hold_s, hurry):
        """Start with this speed and keep it for ``hold_s`` seconds. With ``hurry`` the flux settles faster."""
        self.states = {**self.states, "_speed": speed}
        self._held, self._until = hold_s > 0, hold_s
        if hurry:
            ohms, per_x = np.array(self._ohms[1:]), np.linalg.inv(self._x)[1:, 1:]
            slowest = min(np.linalg.eigvals(self._w0 * ohms[:, None] * per_x).real)  # 1/s, at a stiff voltage
            self._hurry = max(1.0, float(1 / (SETTLE * slowest)))

    def loaded_speed(self, name, t):
        """Speed at which the motor carries the load that it has at the time t, at rated voltage."""
        load = self.load_pu
        return speed_under_load(name, self.steady_torque, lambda speed: load(t, speed) if callable(load) else load)


class PlacedMotor(Placed):
    """A motor and its place in a circuit."""

    def start(self, stepper, steps):
        return RunningMotor(self, stepper.coupling, steps)


class RunningMotor(Running):
    """A motor during a run."""

    def measure(self, now):
        super().measure(now)
        if self.model._held and now.t > self.model._until - 1e-6 * now.dt:
            self.model._held, self.coupling.told = False, True

    def settings(self):
        return ["load_pu"]

    def set(self, name, value):
        self.model.load_pu = value


def add(circuit, name, nodes, *, rated_va, rated_v, frequency_hz, poles, stator_r_pu, stator_x_pu, magnetizing_x_pu,
        rotor_r_pu, rotor_x_pu, second_cage_pu, inertia_s, load_pu, running, hold_s) -> None:
    """Connect a motor to a circuit. See Circuit.add_induction_motor."""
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
    ohms = [number("stator_r_pu", stator_r_pu, zero=True), number("rotor_r_pu", rotor_r_pu)]
    own, rotor = number("stator_x_pu", stator_x_pu, zero=True), number("rotor_x_pu", rotor_x_pu, zero=True)
    if own + rotor == 0:
        raise ValueError(f"{name}: stator_x_pu and rotor_x_pu must not both be zero")
    core = number("magnetizing_x_pu", magnetizing_x_pu)
    x = [[own + core, core], [core, core + rotor]]
    if second_cage_pu is not None:
        try:
            ohm, reactance = second_cage_pu
        except (TypeError, ValueError):
            raise ValueError(f"{name}: second_cage_pu needs a resistance and a reactance") from None
        ohms.append(number("the resistance of the second cage", ohm))
        reactance = number("the reactance of the second cage", reactance)
        x = [[own + core, core, core], [core, core + rotor, core + rotor],
             [core, core + rotor, core + rotor + reactance]]
    if not callable(load_pu):
        load_pu = float(load_pu)
        if not math.isfinite(load_pu):
            raise ValueError(f"{name}: load_pu must be a finite number or a function f(t, speed)")
    motor = Motor(**base, poles=int(poles), ohms=ohms, reactances=x, inertia_s=number("inertia_s", inertia_s),
                  load_pu=load_pu)
    hold_s = number("hold_s", hold_s, zero=True)
    if running:
        by_load = isinstance(running, (bool, np.bool_))
        speed = motor.loaded_speed(name, hold_s) if by_load else float(running)
        if not math.isfinite(speed):
            raise ValueError(f"{name}: running must be True, False or a finite speed")
        motor.turn_from_the_start(speed, hold_s, hurry=by_load)

    labels = tuple(f"{name}.{phase}" for phase in motor.terminals)
    free = {f"{name}:leak {phase}": node for phase, node in zip(motor.terminals, nodes) if node != "0"}
    leaks = frozenset(free)
    taken = circuit._names & {name, *labels, *leaks}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")
    for leak, node in free.items():
        circuit.add_resistor(leak, node, "0", LEAK * base["rated_v"] ** 2 / base["rated_va"])
    circuit._names |= {name, *labels}
    circuit._models[name] = Assembly(
        f"M {name:<8} {','.join(nodes)}  induction motor, {base['rated_va']:g} VA, {base['rated_v']:g} V, "
        f"{int(poles)} poles", leaks, leaks, {})
    circuit._controlled[name] = PlacedMotor(name, motor, nodes, ("0",) * 3, False, labels)
