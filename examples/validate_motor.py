"""Check the induction motor against differential equations.

Run python examples/validate_motor.py --out benchmark-run from the checkout. The
reference describes the motor by its windings. Three phases of the stator and three
of each cage have inductances that change with the angle of the rotor. Together with
the grid they form one system of differential equations, which SciPy solves with a
tolerance of 1e-11 and without a fixed time step. The model of the package uses flux
linkages as space vectors instead, and the two share no code.

In two more cases the motor runs beside diode bridges, at a bus whose voltage nothing
can change. So the bridges must not change its reactive power, which has to be that of
the equivalent circuit. docs/induction_motor.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from math import cos, degrees, hypot, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import qtransient as qt
from validate_grid_following import straight

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
GRID = 100e-6  # results are compared at instants that all steps share
W = 2 * pi * 60.0
PHASES = "abc"
AXES = 2 * pi / 3 * np.arange(3)  # directions of the three phases of a winding
LOOPS = np.array([[1, 0], [0, 1], [-1, -1]])  # no neutral is connected, so two currents give the third
APART = AXES - AXES[:, None]  # angles between the phases of two windings
#: Mutual inductances of two windings are COSINE cos(angle) + SINE sin(angle) for a peak value of 1.
COSINE, SINE = LOOPS.T @ np.cos(APART) @ LOOPS, -LOOPS.T @ np.sin(APART) @ LOOPS
EVEN = LOOPS.T @ LOOPS

# Data in per unit. A pair is a resistance and a reactance.
#: 50 hp, 460 V. P. C. Krause, O. Wasynczuk and S. D. Sudhoff, Analysis of Electric Machinery
SMALL = dict(va=37.3e3, volts=460.0, poles=4, stator=(0.01534, 0.05324), core=2.3057, rotor=(0.04019, 0.05324),
             second=None, h=0.7916)
#: 500 hp and 1000 hp, 4.16 kV, two cages. Typical data from the documentation of PSCAD's squirrel cage machine
MEDIUM = dict(va=450e3, volts=4160.0, poles=4, stator=(0.066, 0.046), core=3.86, rotor=(0.298, 0.122),
              second=(0.018, 0.105), h=0.2653)
LARGE = dict(va=900e3, volts=4160.0, poles=4, stator=(0.015, 0.091), core=6.319, rotor=(0.0507, 0.1418),
             second=(0.0095, 0.0539), h=0.4951)


class Plant:
    """A motor on a grid with resistance and inductance.

    ``size`` holds the magnitude of the grid voltage of each phase as a function of time.
    ``load`` holds pairs of a time and the torque of the load from then on, as a number or
    a function of the speed. ``speed`` is the speed at the start, which the motor keeps
    until ``until``. True stands for the speed at which it carries its first load. All
    values are in per unit, except for ``va``, ``volts`` and ``grid_va``.
    """

    def __init__(self, *, va, volts, poles, stator, core, rotor, second, h, end, size, load, grid_va, x_over_r,
                 speed=0.0, until=0.0):
        self.va, self.line_v, self.poles, self.h = va, volts, poles, h
        self.stator, self.core, self.rotor, self.second = stator, core, rotor, second
        self.end, self.size, self.load, self.until = end, size, load, until
        self.volts, self.amps, ohm = volts * sqrt(2 / 3), va / volts * sqrt(2 / 3), volts ** 2 / va
        self.grid_r = volts ** 2 / grid_va / hypot(1, x_over_r)
        self.grid_l = self.grid_r * x_over_r / W
        self.speed = self.loaded_speed() if speed is True else speed

        henry, count = ohm / W, 2 if second is None else 3
        peak = 2 / 3 * core * henry  # largest mutual inductance of a stator phase and a rotor phase
        ohms = [self.grid_r + stator[0] * ohm, rotor[0] * ohm]
        own = np.zeros((count, count))
        own[0, 0], own[1:, 1:] = self.grid_l + stator[1] * henry, rotor[1] * henry
        if second is not None:
            ohms.append(second[0] * ohm)
            own[2, 2] += second[1] * henry
        self.ohms = np.kron(np.diag(ohms), EVEN)
        still, moving = np.zeros((count, count)), np.zeros((count, count))
        still[0, 0] = still[1:, 1:] = peak  # windings that do not move against each other
        moving[0, 1:] = peak  # the stator against the cages
        self.fixed = np.kron(own, EVEN) + np.kron(still, COSINE)
        self.cosine, self.sine = np.kron(moving, COSINE), np.kron(moving, SINE)

    # --------------------------------------------------------------- the same case for the package
    def circuit(self):
        net = qt.Circuit("motor")
        for k, phase in enumerate(PHASES):
            wave = lambda t, k=k: self.source(t)[k]
            wave.before_start = qt.sine(self.volts * self.size[k](0.0), 60, 90 - degrees(AXES[k]))
            net.add_voltage_source(f"V{phase}", f"s{phase}", "0", wave, r_series=self.grid_r)
            net.add_inductor(f"L{phase}", f"s{phase}", phase, self.grid_l)
        return self.add_motor(net)

    def add_motor(self, net):
        first = self.load[0][1]
        return net.add_induction_motor(
            "M", list(PHASES), rated_va=self.va, rated_v=self.line_v, frequency_hz=60, poles=self.poles,
            stator_r_pu=self.stator[0], stator_x_pu=self.stator[1], magnetizing_x_pu=self.core,
            rotor_r_pu=self.rotor[0], rotor_x_pu=self.rotor[1], second_cage_pu=self.second, inertia_s=self.h,
            load_pu=(lambda t, speed: first(speed)) if callable(first) else first, running=self.speed,
            hold_s=self.until)

    def control(self, now):
        """Set the later loads, which are numbers."""
        for begin, torque in self.load[1:]:
            if now.step == round(begin / now.dt):
                now.set("M.load_pu", torque)

    def run(self, dt, end=None, **options):
        return qt.simulate(self.circuit(), dt, end or self.end, control=self.control, **options)

    # ------------------------------------------------------------------------------ the reference
    def source(self, t):
        return [self.volts * size(t) * cos(W * t - turn) for size, turn in zip(self.size, AXES)]

    def loaded_speed(self):
        """Speed at which the motor carries its first load at rated voltage, from its equivalent circuit."""
        load = self.load[0][1]

        def surplus(speed):
            return self.phasors(speed)["torque"] - (load(speed) if callable(load) else load)

        side = -1 if surplus(1.0) < 0 else 1
        far = next(slip for slip in np.geomspace(1e-5, 1, 2000) if side * surplus(1 + side * slip) < 0)
        return brentq(surplus, 1.0, 1 + side * far, xtol=1e-14)

    def phasors(self, speed, volts=1.0):
        """Steady state at a constant speed: stator current, torque and power in per unit."""
        slip = 1 - speed or 1e-12
        branches = [self.rotor[0] / slip]
        if self.second:
            branches.append(self.second[0] / slip + 1j * self.second[1])
        rotor = 1j * self.rotor[1] + 1 / sum(1 / z for z in branches)
        core = 1j * self.core
        amps = volts / (complex(*self.stator) + 1 / (1 / core + 1 / rotor))
        crossing = volts - amps * complex(*self.stator)  # voltage of the core
        across = amps - crossing / core  # current of the rotor
        return {"amps": amps, "torque": (crossing * across.conjugate()).real, "power": volts * amps.conjugate()}

    def turned(self, angle):
        """Mutual inductances of the stator and the cages at an angle, and how fast they change with it."""
        c, s = cos(angle), sin(angle)
        return c * self.cosine + s * self.sine, c * self.sine - s * self.cosine

    def torque(self, y):
        """Torque in per unit from the currents and the angle."""
        return W / self.va * (y[:-2] @ self.turned(y[-2])[1] @ y[:-2])

    def slopes(self, t, y, load, held):
        """Derivatives of the loop currents of all windings, of the electrical angle and of the speed."""
        j, angle, speed = y[:-2], y[-2], y[-1]
        mutual, change = self.turned(angle)
        push = -(self.ohms + W * speed * (change + change.T)) @ j
        push[:2] += LOOPS.T @ self.source(t)
        slope = np.linalg.solve(self.fixed + mutual + mutual.T, push)
        turning = 0.0 if held else self.torque(y) - (load(speed) if callable(load) else load)
        return [*slope, W * speed, turning / (2 * self.h)]

    def first(self):
        """The states at t = 0: no currents, and the given speed."""
        return np.r_[np.zeros(len(self.fixed) + 1), self.speed]

    def solve(self, times, tolerance=1e-11):
        """What the package reports, at these times."""
        y = self.first()
        states, scale = np.zeros((len(times), len(y))), np.r_[np.full(len(y) - 2, self.amps), 1.0, 1.0]
        kinks = {0.0, self.until, times[-1], *(t for size in self.size for t in size.times), *dict(self.load)}
        kinks = sorted(t for t in kinks if t <= times[-1])
        for begin, end in zip(kinks, kinks[1:]):
            load = next(torque for start, torque in reversed(self.load) if start <= begin)
            s = solve_ivp(self.slopes, (begin, end), y, args=(load, begin < self.until), method="DOP853",
                          rtol=tolerance, atol=tolerance * scale, dense_output=True)
            now = (times > begin) & (times <= end)
            if now.any():
                states[now] = s.sol(times[now]).T
            y = s.y[:, -1]
        amps = states[:, :2] @ LOOPS.T
        rise = np.array([self.slopes(t, state, 0.0, True)[:2] for t, state in zip(times, states)]) @ LOOPS.T
        volts = np.array([self.source(t) for t in times]) - self.grid_r * amps - self.grid_l * rise
        return {"amps": amps.T, "volts": volts.T, "speed": states[:, -1] * 120 * 60 / self.poles,
                "torque": np.array([self.torque(y) for y in states]) * self.va * self.poles / 2 / W}


def found(run, times):
    """What the package gives at these times, like Plant.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    return {"amps": np.array([run.i(f"M.{phase}")[k] for phase in PHASES]),
            "volts": np.array([run.v(phase)[k] for phase in PHASES]),
            "speed": run.signals["M.rpm"][k], "torque": run.signals["M.torque"][k]}


# ----------------------------------------------------------------------------------------- the cases
ON = straight((0, 0), (20e-3, 1))
SAG = straight((0, 0), (20e-3, 1), (0.3, 1), (0.305, 0.4), (0.4, 0.4), (0.405, 1))
DEEP = straight((0, 0), (20e-3, 1), (0.5, 1), (0.505, 0.2), (0.65, 0.2), (0.655, 1))
CASES = {
    # A pump, whose torque grows with the square of the speed
    "start, one cage": Plant(**SMALL, end=1.0, size=(ON,) * 3, load=[(0.0, lambda speed: 0.9 * speed ** 2)],
                             grid_va=1e6, x_over_r=5.0),
    "sag of two phases, two cages": Plant(**MEDIUM, end=0.8, size=(ON, SAG, SAG), speed=True, until=0.2,
                                          load=[(0.0, lambda speed: 0.8 * speed ** 2)], grid_va=10e6, x_over_r=10.0),
    # A turbine drives the motor. Its torque falls at 0.3 s, and later the voltage of the grid collapses
    "generator, two cages": Plant(**LARGE, end=1.0, size=(DEEP,) * 3, speed=True, until=0.2,
                                  load=[(0.0, -0.8), (0.3, -0.5)], grid_va=15e6, x_over_r=10.0),
}
QUANTITIES = {"amps": ("phase current", "A"), "volts": ("voltage", "V"), "torque": ("torque", "N m"),
              "speed": ("speed", "rpm")}
BRIDGES = {"beside a diode bridge": 1, "beside five diode bridges": 5}


def beside_bridges(bridges, dt, end=0.4):
    """Reactive power of a loaded 1000 hp motor beside diode bridges, all at ideal sources, and its exact value."""
    plant = Plant(**LARGE, end=end, size=(ON,) * 3, load=[(0.0, 0.8)], grid_va=1e9, x_over_r=5.0, speed=True)
    ohm, net = plant.line_v ** 2 / plant.va, qt.Circuit("motor beside diode bridges")
    for k, phase in enumerate(PHASES):
        net.add_voltage_source(f"V{phase}", phase, "0", qt.sine(plant.volts, 60, 90 - degrees(AXES[k])))
    plant.add_motor(net)
    for n in range(bridges):
        ends = [f"{phase}{n}" for phase in PHASES]
        for phase, node in zip(PHASES, ends):
            net.add_inductor(f"X{node}", phase, node, 0.05 * ohm / W)
        net.add_rectifier(f"D{n}", ends, f"plus{n}", f"minus{n}")
        net.add_capacitor(f"C{n}", f"plus{n}", f"minus{n}", 3 / ohm / W)
        net.add_resistor(f"R{n}", f"plus{n}", f"minus{n}", (2 + 0.13 * n) * ohm)
        net.add_resistor(f"G{n}", f"minus{n}", "0", 1e5 * ohm)
    run = qt.simulate(net, dt, end, start="steady")
    six_cycles = round(0.1 / dt)
    return run, run.signals["M.q"][-six_cycles:].mean(), plant.phasors(plant.speed)["power"].imag * plant.va


def rows(steps=STEPS):
    """Largest errors of the package against the differential equations and the equivalent circuit."""
    out = []
    for name, case in CASES.items():
        times = GRID * np.arange(1, round(case.end / GRID) + 1)
        exact = case.solve(times)
        for dt in steps:
            run = case.run(dt)
            ours = found(run, times)
            out += [dict(case=name, reference="differential equations", quantity=quantity, unit=unit, dt_s=dt,
                         max_error=float(np.abs(ours[key] - exact[key]).max()), peak=float(np.abs(exact[key]).max()),
                         solves=run.solver["solves"]) for key, (quantity, unit) in QUANTITIES.items()]
    for name, bridges in BRIDGES.items():
        for dt in steps:
            run, power, exact = beside_bridges(bridges, dt)
            out.append(dict(case=name, reference="equivalent circuit", quantity="reactive power", unit="var", dt_s=dt,
                            max_error=float(abs(power - exact)), peak=float(exact), solves=run.solver["solves"]))
    return out


def study():
    """All rows. Raise an error if a result is not second order in the time step."""
    table = rows()
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in table):
        first, *_, last = (r for r in table if (r["case"], r["quantity"]) == key)
        # Second order would divide the error by the square of this ratio.
        if last["max_error"] > first["max_error"] / (first["dt_s"] / last["dt_s"]) ** 1.5:
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = study()
    with (args.out / "motor.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:30s} {r['quantity']:14s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    print(f"Saved {args.out / 'motor.csv'}")


if __name__ == "__main__":
    main()
