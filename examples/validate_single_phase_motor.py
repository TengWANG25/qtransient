"""Check the single-phase motor against differential equations.

Run python examples/validate_single_phase_motor.py --out benchmark-run from the checkout.
The reference describes the motor by its windings, in ohms and henries. Two windings of
the stator stand still, two of the rotor turn with the shaft, and their mutual inductances
change with its angle. Together with the grid they form one system of differential
equations, which SciPy solves with a tolerance of 1e-11 and without a fixed time step. The
model of the package uses flux linkages in stationary coordinates instead, and the two
share no code. docs/single_phase_motor.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from math import cos, hypot, pi, sin, sqrt, tanh
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import qtransient as qt
from validate_grid_following import straight

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
GRID = 100e-6  # results are compared at instants that all steps share
W = 2 * pi * 60.0

# Data of one motor in per unit. A pair is a resistance and a leakage reactance.
#: Typical air conditioner, the default motor of GridLAB-D. Its model follows B. Lesieutre, D. Kosterev and
#: J. Undrill, Phasor modeling approach for single phase A/C motors, doi:10.1109/PES.2008.4596554
TYPICAL = dict(va=3500.0, volts=240.0, main=(0.0365, 0.0544), auxiliary=(0.0729, 0.0761), turns=1.22, core=2.28,
               rotor=(0.0486, 0.05), capacitor=2.779, h=0.04)
#: Compressor motor of 230 V, in ohm and henry in the LBNL report "Analysis of FIDVR using RTDS" of 2012. It is the
#: motor of Y. Liu, V. Vittal, J. Undrill and J. H. Eto, doi:10.1109/TPWRS.2013.2275256
OHM = 230.0 ** 2 / 5000.0
COMPRESSOR = dict(va=5000.0, volts=230.0, main=(0.3 / OHM, 0.5 / OHM), auxiliary=(0.3 / OHM, 0.5 / OHM), turns=1.4,
                  core=30 / OHM, rotor=(0.3 / OHM, 0.2 / OHM), capacitor=1 / (W * 40e-6) / OHM,
                  h=0.5 * 7800 * pi / 32 * 0.2 * 0.065 ** 4 * W ** 2 / 5000)
NEWTON_METRE = W / 5000.0  # in per unit of this motor


class Plant:
    """Equal motors on a single-phase grid with resistance and inductance.

    ``size`` is the magnitude of the grid voltage and ``units`` the number of motors, both as
    functions of time. The true number follows with a time constant of 2 ms. ``steady`` and
    ``pulsating`` are the parts of the load at rated speed: one grows with the square of the
    speed, the other is a triangle with two peaks per turn. ``speed`` is the speed at the
    start, which the motor keeps until ``until``. True stands for the speed at which it
    carries its load at rated voltage. All values are in per unit of one motor, except for
    ``va``, ``volts`` and ``grid_va``.
    """

    def __init__(self, *, va, volts, main, auxiliary, turns, core, rotor, capacitor, h, end, size, steady=0.0,
                 pulsating=0.0, units=1.0, grid_va, x_over_r, speed=0.0, until=0.0):
        self.va, self.volts, self.h = va, volts, h
        self.end, self.size, self.until = end, size, until
        self.main, self.auxiliary, self.turns, self.core, self.rotor = main, auxiliary, turns, core, rotor
        self.capacitor, self.steady, self.pulsating = capacitor, steady, pulsating
        self.units = units if callable(units) else straight((0, units))
        self.grid_r = volts ** 2 / grid_va / hypot(1, x_over_r)
        self.grid_l = self.grid_r * x_over_r / W
        self.speed = self.loaded_speed() if speed is True else speed

        ohm = volts ** 2 / va
        self.farad, self.kgm2 = 1 / (W * capacitor * ohm), 2 * h * va / W ** 2
        self.ohms = ohm * np.diag([main[0], auxiliary[0], rotor[0], rotor[0]])
        self.peak = core * ohm / W  # largest mutual inductance of the main winding and one of the rotor
        self.own = ohm / W * np.diag([main[1] + core, auxiliary[1] + turns ** 2 * core, rotor[1] + core,
                                      rotor[1] + core])
        self.shared = np.zeros((4, 4))
        self.shared[:2, :2] = 1.0  # the grid carries the current of both windings of the stator

    # --------------------------------------------------------------- the same case for the package
    def source(self, t):
        return sqrt(2) * self.volts * self.size(t) * sin(W * t)

    def circuit(self):
        net = qt.Circuit("single-phase motor")
        net.add_voltage_source("V", "s", "0", self.source, r_series=self.grid_r)
        net.add_inductor("L", "s", "a", self.grid_l)
        total = self.steady + self.pulsating
        load = qt.compressor_load(total, pulsating=self.pulsating / total) if total else 0.0
        return net.add_single_phase_motor(
            "M", ["a", "0"], rated_va=self.va, rated_v=self.volts, frequency_hz=60, main_r_pu=self.main[0],
            main_x_pu=self.main[1], auxiliary_r_pu=self.auxiliary[0], auxiliary_x_pu=self.auxiliary[1],
            turns=self.turns, magnetizing_x_pu=self.core, rotor_r_pu=self.rotor[0], rotor_x_pu=self.rotor[1],
            capacitor_x_pu=self.capacitor, inertia_s=self.h, load_pu=load, units=self.units, running=self.speed,
            hold_s=self.until)

    def run(self, dt, end=None, **options):
        return qt.simulate(self.circuit(), dt, end or self.end, **options)

    # ------------------------------------------------------------------------------ the reference
    def phasors(self, speed, volts=1.0):
        """Steady state at a constant speed from two revolving fields: currents of the windings, torque and power."""
        half, slip = 0.5j * self.core, 1 - speed or 1e-12
        forward, backward = (1 / (1 / half + 1 / complex(self.rotor[0] / (2 * s), self.rotor[1] / 2))
                             for s in (slip, 2 - slip))
        n, both, apart = self.turns, forward + backward, forward - backward
        z = [[complex(*self.main) + both, -1j * n * apart],
             [1j * n * apart, complex(self.auxiliary[0], self.auxiliary[1] - self.capacitor) + n ** 2 * both]]
        i_m, i_a = np.linalg.solve(z, [volts, volts])
        torque = ((abs(i_m) ** 2 + n ** 2 * abs(i_a) ** 2) * apart.real
                  + 2 * n * (i_a * i_m.conjugate()).imag * both.real)
        return {"main": i_m, "auxiliary": i_a, "torque": torque, "power": volts * (i_m + i_a).conjugate()}

    def loaded_speed(self):
        """Fastest speed at which the motor carries its load at rated voltage."""
        def surplus(speed):
            return self.phasors(speed)["torque"] - self.steady * speed ** 2 - self.pulsating

        slip = next(s for s in np.geomspace(1e-5, 1, 2000) if surplus(1 - s) > 0)
        return brentq(surplus, 1.0, 1 - slip, xtol=1e-14)

    def load(self, speed, angle):
        """Torque of the load in newton metres."""
        part = angle / pi % 1.0  # two peaks per turn
        torque = self.steady * speed ** 2 + 2 * self.pulsating * (1 - abs(1 - 2 * part))
        return torque * tanh(speed / 1e-3) * self.va / W

    def turned(self, angle):
        """Mutual inductances of stator and rotor at an angle, and how fast they change with it."""
        c, s, n = self.peak * cos(angle), self.peak * sin(angle), self.turns
        mutual, change = np.zeros((4, 4)), np.zeros((4, 4))
        mutual[:2, 2:] = [[c, -s], [-n * s, -n * c]]
        change[:2, 2:] = [[-s, -c], [-n * c, n * s]]
        return mutual + mutual.T, change + change.T

    def torque(self, y):
        """Torque in newton metres from the currents and the angle."""
        return y[:4] @ self.turned(y[5])[1] @ y[:4] / 2

    def slopes(self, t, y, held):
        """Derivatives of the four currents, the capacitor voltage, the angle, the speed and the number of motors."""
        j, v_c, angle, speed, count = y[:4], y[4], y[5], y[6], y[7]
        mutual, change = self.turned(angle)
        v, growing = self.source(t), (self.units(t) - count) / 2e-3
        push = [v, v - v_c, 0.0, 0.0] - (self.ohms + W * speed * change
                                         + (count * self.grid_r + growing * self.grid_l) * self.shared) @ j
        slope = np.linalg.solve(self.own + mutual + count * self.grid_l * self.shared, push)
        turning = 0.0 if held else (self.torque(y) - self.load(speed, angle)) / self.kgm2 / W
        return [*slope, j[1] / self.farad, W * speed, turning, growing]

    def solve(self, times, tolerance=1e-11):
        """What the package reports, at these times."""
        y = np.r_[np.zeros(6), self.speed, self.units(0.0)]
        scale = np.r_[np.full(4, self.va / self.volts), self.volts, 1.0, 1.0, 1.0]
        states = np.zeros((len(times), 8))
        kinks = sorted(t for t in {0.0, self.until, times[-1], *self.size.times, *self.units.times} if t <= times[-1])
        for begin, end in zip(kinks, kinks[1:]):
            s = solve_ivp(self.slopes, (begin, end), y, args=(begin < self.until,), method="DOP853", rtol=tolerance,
                          atol=tolerance * scale, dense_output=True)
            now = (times > begin) & (times <= end)
            if now.any():
                states[now] = s.sol(times[now]).T
            y = s.y[:, -1]
        rise = np.array([self.slopes(t, y, True) for t, y in zip(times, states)])
        count, both = states[:, 7], states[:, 0] + states[:, 1]
        volts = (np.array([self.source(t) for t in times]) - self.grid_r * count * both
                 - self.grid_l * (count * (rise[:, 0] + rise[:, 1]) + rise[:, 7] * both))
        return {"amps": count * both, "volts": volts, "capacitor": states[:, 4], "speed": states[:, 6] * 3600,
                "torque": np.array([self.torque(y) for y in states])}


def found(run, times):
    """What the package gives at these times, like Plant.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    return {"amps": run.i("M")[k], "volts": run.v("a")[k], "capacitor": run.signals["M.capacitor"][k],
            "speed": run.signals["M.rpm"][k], "torque": run.signals["M.torque"][k]}


# ----------------------------------------------------------------------------------------- the cases
def sag(begin, end, depth, last=1.0, ramp=0.5e-3):
    """Magnitude of the voltage: it rises in 20 ms and later falls to ``depth`` between two times."""
    return straight((0, 0), (20e-3, 1), (begin, 1), (begin + ramp, depth), (end, depth), (end + ramp, last))


LOAD = dict(steady=6 * NEWTON_METRE, pulsating=8 * NEWTON_METRE)  # 14 N m, one of the loads in the same report
CASES = {
    "start with a small load": Plant(**TYPICAL, end=0.5, size=straight((0, 0), (20e-3, 1)), steady=0.4, grid_va=100e3,
                                     x_over_r=0.5),
    # As published for this motor, the instant of a sag to 60 % decides whether it stalls. Three cycles are our choice
    "sag at a zero of the voltage": Plant(**COMPRESSOR, **LOAD, end=0.6, size=sag(0.3, 0.35, 0.6), grid_va=1e6,
                                          x_over_r=0.5, speed=True, until=0.1),
    "sag at a peak of the voltage": Plant(**COMPRESSOR, **LOAD, end=0.6, size=sag(0.3 + 1 / 240, 0.35 + 1 / 240, 0.6),
                                          grid_va=1e6, x_over_r=0.5, speed=True, until=0.1),
    # A hundred motors stall together and keep the voltage low. Then most of them are disconnected
    "hundred units on a weak grid": Plant(**TYPICAL, steady=0.4, pulsating=0.65, end=0.8, size=sag(0.3, 0.4, 0.4),
                                          grid_va=2e6, x_over_r=1.0, speed=True, until=0.1,
                                          units=straight((0, 100), (0.55, 100), (0.75, 20))),
}
QUANTITIES = {"amps": ("current", "A"), "volts": ("voltage", "V"), "capacitor": ("capacitor voltage", "V"),
              "torque": ("torque", "N m"), "speed": ("speed", "rpm")}


def rows(steps=STEPS):
    """Largest errors of the package against the differential equations."""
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
    with (args.out / "single_phase_motor.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:30s} {r['quantity']:18s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    print(f"Saved {args.out / 'single_phase_motor.csv'}")


if __name__ == "__main__":
    main()
