"""Check the grid-following inverter against differential equations and against eigenvalues.

Run python examples/validate_grid_following.py --out benchmark-run from the checkout.
The reference writes the same inverter as a system of differential equations for
space vectors, with the filter inductor and with both parts of every PI
controller. SciPy solves it with a tolerance of 1e-11. It has no fixed time step
and shares no code with the model of the package. On a weak grid the eigenvalues
of the linearized equations tell how fast an oscillation grows or decays.
docs/grid_following.md explains the cases.
"""
from __future__ import annotations

import argparse
import cmath
import csv
from bisect import bisect_right
from math import cos, hypot, pi, radians, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

import qtransient as qt

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
GRID = 100e-6  # results are compared at instants that all steps share
W = 2 * pi * 60.0
ANGLES = (0.0, -120.0, 120.0)
TURN = cmath.exp(2j * pi / 3)
AWAKE, LOWEST = 0.01, 0.1  # shares of the rated voltage: the inverter starts, the references stop growing


def straight(*points):
    """Function of time along straight lines between points (time, value). Two points at one time are a jump."""
    times, values = zip(*points)

    def f(t):
        k = bisect_right(times, t) - 1
        if k < 0 or k + 1 == len(times):
            return values[max(k, 0)]
        return values[k] + (values[k + 1] - values[k]) * (t - times[k]) / (times[k + 1] - times[k])

    f.times = times
    return f


ON = straight((0, 0), (20e-3, 1))  # the voltage of the grid grows from zero, so nothing jumps at t = 0


class Case:
    """An inverter on a grid with resistance and inductance.

    ``size`` holds the magnitude of the grid voltage of each phase and ``p`` and
    ``q`` the set-points as functions of time, all in per unit. ``angle`` shifts the
    grid voltage, in degrees. The inverter has the default values of
    Circuit.add_grid_following_inverter where nothing else is given.
    """

    def __init__(self, *, end, size=(ON, ON, ON), p=straight((0, 0)), q=straight((0, 0)), angle=straight((0, 0)),
                 scr=5.0, x_over_r=10.0, rated_va=1e6, rated_v=480.0, priority="q", x=0.15, r=0.005, b=0.05,
                 damping=0.5, current_s=1e-3, pll_hz=10.0, filter_s=5e-3, limit=1.1):
        self.end, self.size, self.p, self.q, self.angle = end, size, p, q, angle
        self.shapes = *size, p, q, angle  # every function of time. The solver stops at their kinks
        self.va, self.line_v, self.priority = rated_va, rated_v, priority
        self.volts, self.amps = rated_v * sqrt(2 / 3), rated_va / rated_v * sqrt(2 / 3)  # peak values of a phase
        ohm = self.volts / self.amps
        self.grid_r = ohm / scr / hypot(1, x_over_r)
        self.grid_l = self.grid_r * x_over_r / W
        self.options = dict(filter_x_pu=x, filter_r_pu=r, capacitor_pu=b, damping_pu=damping, current_loop_s=current_s,
                            pll_hz=pll_hz, voltage_filter_s=filter_s, current_limit_pu=limit, priority=priority)
        self.r, self.l, self.c, self.damping = r * ohm, x * ohm / W, b / ohm / W, damping * ohm
        self.kp, self.ki = self.l / current_s, self.r / current_s
        self.pll_kp, self.pll_ki = sqrt(2) * 2 * pi * pll_hz, (2 * pi * pll_hz) ** 2
        self.filter_s, self.limit = filter_s, limit * self.amps
        self.shunt = 1 / (self.damping + 1 / (1j * W * self.c))
        #: Sizes of the states, for one relative tolerance.
        self.scale = np.array([self.amps] * 4 + [self.volts] * 2 + [1.0, 100.0] + [self.volts] * 3)

    def circuit(self):
        """The same case for the package."""
        net = qt.Circuit("grid-following inverter")
        for phase, size, shift in zip("abc", self.size, ANGLES):
            net.add_voltage_source(f"V{phase}", f"s{phase}", "0", self.grid_voltage(size, shift), r_series=self.grid_r)
            net.add_inductor(f"L{phase}", f"s{phase}", phase, self.grid_l)
        return net.add_grid_following_inverter(
            "PV", ["a", "b", "c"], rated_va=self.va, rated_v=self.line_v, frequency_hz=60,
            p_w=lambda t: self.va * self.p(t), q_var=lambda t: self.va * self.q(t), **self.options)

    def grid_voltage(self, size, shift):
        def wave(t):
            return self.volts * size(t) * cos(W * t + radians(shift + self.angle(t)))
        wave.before_start = qt.sine(self.volts * size(0.0), 60, 90 + shift + self.angle(0.0))
        return wave

    # ------------------------------------------------------------- the differential equations
    def reference(self, p, q, level):
        """Current reference d + jq, limited."""
        level = max(level, LOWEST * self.volts)
        d, q = 2 / 3 * p * self.va / level, -2 / 3 * q * self.va / level
        d, q = d + self.shunt.real * level, q + self.shunt.imag * level
        if self.priority == "q":
            q = min(max(q, -self.limit), self.limit)
            most = sqrt(self.limit ** 2 - q ** 2)
            d = min(max(d, -most), most)
        else:
            d = min(max(d, -self.limit), self.limit)
            most = sqrt(self.limit ** 2 - d ** 2)
            q = min(max(q, -most), most)
        return complex(d, q)

    def slopes(self, y, grid, p, q, running=True, turning=0.0):
        """Time derivatives of all states and the voltages at the terminals and of the bridge.

        States: currents of the grid and of the filter inductor, capacitor voltage
        (space vectors), angle and integral of the phase-locked loop, filtered voltage and
        integral of the current controllers. ``turning`` is the speed of the frame of
        the space vectors.
        """
        i_grid, i, v_c = complex(y[0], y[1]), complex(y[2], y[3]), complex(y[4], y[5])
        angle, integral, level, push = y[6], y[7], y[8], complex(y[9], y[10])
        v = v_c + self.damping * (i_grid + i)
        slope_grid = (grid - self.grid_r * i_grid - v) / self.grid_l - 1j * turning * i_grid
        slope_c = (i_grid + i) / self.c - 1j * turning * v_c
        if not running:
            return [slope_grid.real, slope_grid.imag, 0, 0, slope_c.real, slope_c.imag, 0, 0, 0, 0, 0], v, v
        frame = cmath.exp(-1j * angle)
        v_dq, i_dq = v * frame, i * frame
        speed = W + integral + self.pll_kp * v_dq.imag / self.volts
        error = self.reference(p, q, level) - i_dq
        bridge = (v_dq + self.kp * error + push + 1j * speed * self.l * i_dq) / frame
        slope = (bridge - self.r * i - v) / self.l - 1j * turning * i
        return [slope_grid.real, slope_grid.imag, slope.real, slope.imag, slope_c.real, slope_c.imag, speed - turning,
                self.pll_ki * v_dq.imag / self.volts, (v_dq.real - level) / self.filter_s,
                self.ki * error.real, self.ki * error.imag], v, bridge

    def inputs(self, t):
        """Space vector of the grid voltage, and both set-points."""
        a, b, c = (self.grid_voltage(size, shift)(t) for size, shift in zip(self.size, ANGLES))
        return 2 / 3 * (a + b * TURN + c / TURN), self.p(t), self.q(t)

    def solve(self, times, tolerance=1e-11, waits=True, first=None):
        """What the package reports, at these times: currents and voltages in A and V, the loop in Hz.

        With ``waits`` the inverter starts like that of the package, when the voltage
        reaches 1 % of the rated one. Otherwise its controls run from t = 0, with the
        states ``first`` or with zero for all of them.
        """
        scale, out = self.scale, np.zeros((len(times), len(self.scale)))
        kinks = {0.0, *times[-1:], *(t for f in self.shapes for t in f.times)}
        ends = sorted(t for t in kinks if t <= times[-1])

        def advance(start, end, y, running, stop=None):
            """From one kink to the next. The functions of time are read inside the interval, so not beyond a jump."""
            inside = lambda t: min(max(t, start + 1e-12), end - 1e-12)

            def f(t, y):
                return np.array(self.slopes(y * scale, *self.inputs(inside(t)), running)[0]) / scale

            s = solve_ivp(f, (start, end), y / scale, method="DOP853", rtol=tolerance, atol=tolerance,
                          events=stop, dense_output=True)
            if not s.success:
                raise ArithmeticError(s.message)
            now = (times > start + 1e-12) & (times <= s.t[-1] + 1e-12)
            if now.any():
                out[now] = (s.sol(times[now]) * scale[:, None]).T
            return s.t[-1], s.y[:, -1] * scale

        def awake(t, y):
            return abs(complex(y[4], y[5]) + self.damping / (self.volts / self.amps) * complex(y[0], y[1])) - AWAKE

        awake.terminal, awake.direction = True, 1
        y, started = np.zeros(len(scale)) if first is None else first, None if waits else 0.0
        for start, end in zip(ends, ends[1:]):
            if started is None:
                t, y = advance(start, end, y, False, awake)
                if t < end:  # the inverter starts with the angle and the voltage that it finds
                    started, v = t, self.slopes(y, *self.inputs(t), False)[1]
                    y[6], y[8] = cmath.phase(v), abs(v)
                    start = t
                else:
                    continue
            _, y = advance(start, end, y, True)
        late = np.array(times) + 1e-12  # the bridge right after a jump of a set-point
        found = [self.slopes(y, *self.inputs(t), t > started) for t, y in zip(late, out)]
        slopes, volts, bridge = (np.array(part) for part in zip(*found))
        amps, on = -(out[:, 0] + 1j * out[:, 1]), late > started
        turns = 1 / np.array([1, TURN, TURN.conjugate()])[:, None]
        return dict(currents=(amps * turns).real, volts=volts, hz=np.where(on, slopes[:, 6], W) / (2 * pi),
                    i=(out[:, 2] + 1j * out[:, 3]) * np.exp(-1j * out[:, 6]), bridge=sqrt(1.5) * on * np.abs(bridge),
                    states=out)

    # ------------------------------------------------------------- small signals
    def eigenvalues(self, p, q):
        """Operating point in a frame that turns with the grid, and the eigenvalues there, in 1/s."""
        f = lambda y: np.array(self.slopes(y * self.scale, self.volts, p, q, turning=W)[0]) / self.scale
        guess = np.r_[-p, q, p, -q, 1, 0, 0, 0, 1, p * self.r / self.volts * self.amps, 0]
        point = root(f, guess, tol=1e-13)
        if not np.abs(f(point.x)).max() < 1e-7:
            raise ArithmeticError("no operating point")
        h, size = 1e-5, len(guess)
        jacobian = np.column_stack([(f(point.x + h * e) - f(point.x - h * e)) / (2 * h) for e in np.eye(size)])
        return point.x * self.scale, np.linalg.eigvals(jacobian)


# ----------------------------------------------------------------- the cases
def sagging(depth):
    """Voltage of the grid that rises at the start and falls to ``depth`` for a tenth of a second."""
    return straight((0, 0), (20e-3, 1), (160e-3, 1), (165e-3, depth), (260e-3, depth), (265e-3, 1))


ACTIVE = straight((0, 0), (60e-3, 0), (70e-3, 0.8))
REACTIVE = straight((0, 0), (120e-3, 0), (125e-3, 0.3))
JUMP = straight((0, 0), (120e-3, 0), (120e-3, 0.3))
SAGS = {
    "sag with a phase jump": Case(end=0.36, size=(sagging(0.5),) * 3, p=ACTIVE, q=JUMP, angle=straight(
        (0, 0), (160e-3, 0), (165e-3, -20), (260e-3, -20), (265e-3, 0))),
    "sag of one phase": Case(end=0.36, size=(sagging(0.4), ON, ON), p=ACTIVE, q=REACTIVE),
}


def reported(run, times):
    """What the package gives at these times, like Case.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    v, signal = np.array([run.v(phase) for phase in "abc"])[:, k], lambda name: run.signals["PV." + name][k]
    return dict(currents=np.array([run.i("PV." + phase) for phase in "abc"])[:, k],
                volts=2 / 3 * (v[0] + v[1] * TURN + v[2] / TURN), hz=signal("hz"),
                i=signal("id") + 1j * signal("iq"), bridge=signal("e"))


def sag_rows(steps=STEPS):
    """Largest errors of the package against the differential equations."""
    rows = []
    for name, case in SAGS.items():
        times = GRID * np.arange(1, round(case.end / GRID) + 1)
        exact = case.solve(times)
        for dt in steps:
            run = qt.simulate(case.circuit(), dt, case.end)
            ours = reported(run, times)
            for key, quantity, unit in (("currents", "phase current", "A"), ("volts", "voltage", "V"),
                                        ("hz", "frequency of the loop", "Hz"), ("bridge", "bridge voltage", "V")):
                rows.append(dict(case=name, reference="differential equations", quantity=quantity, unit=unit,
                                 dt_s=dt, max_error=float(np.abs(ours[key] - exact[key]).max()),
                                 peak=float(np.abs(exact[key]).max()), solves=run.solver["solves"]))
    return rows


# ------------------------------------------------------------- a weak grid
RATIOS = (1.7, 1.8, 2.0)  # short-circuit ratio of the grid


def weak_grid(scr, pll_hz=50.0):
    """Both set-points rise smoothly, and a small jump of the reactive power starts an oscillation."""
    def smooth(level, jump=0.0):
        def f(t):
            x = min(max((t - 30e-3) / 100e-3, 0.0), 1.0)
            return level * x * x * (3 - 2 * x) + (jump if t > 170e-3 - 1e-9 else 0.0)
        f.times = (30e-3, 130e-3, 170e-3)
        return f
    return Case(end=0.23, scr=scr, pll_hz=pll_hz, p=smooth(0.8), q=smooth(0.2, 1e-4))


def oscillation(t, x, near):
    """Growth rate and angular frequency of the oscillation in x whose value is closest to ``near``.

    A sum of n exponentials and a constant obeys a linear recursion with n + 1
    coefficients. Its characteristic roots give the exponents (Prony's method).
    """
    order, h = 6, t[1] - t[0]
    past = np.column_stack([x[order - 1 - j:len(x) - 1 - j] for j in range(order)] + [np.ones(len(x) - order)])
    weights = np.linalg.lstsq(past, x[order:], rcond=None)[0]
    found = np.log(np.roots(np.r_[1, -weights[:-1]]).astype(complex)) / h
    return found[np.argmin(np.abs(found - near))]


def stability_rows(steps=STEPS, ratios=RATIOS):
    """Growth rates and frequencies of the oscillation on a weak grid, from eigenvalues and from runs."""
    rows = []
    for scr in ratios:
        case = weak_grid(scr)
        modes = case.eigenvalues(0.8, 0.2001)[1]
        exact = max(modes[modes.imag > 300], key=lambda s: s.real)
        for dt in steps:
            run, every = qt.simulate(case.circuit(), dt, case.end), round(200e-6 / dt)
            late = slice(round(180e-3 / dt), None, every)
            ours = oscillation(run.t[late], run.signals["PV.hz"][late], exact)
            rows.append(dict(short_circuit_ratio=scr, dt_s=dt, growth_eigenvalue=exact.real, growth_run=ours.real,
                             hz_eigenvalue=exact.imag / (2 * pi), hz_run=ours.imag / (2 * pi)))
    return rows


def study():
    """Rows for both files. Raise an error if a result is not second order in the time step."""
    rows = sag_rows()
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in rows):
        first, *_, last = (r for r in rows if (r["case"], r["quantity"]) == key)
        # Second order would divide the error by the square of this ratio.
        if last["max_error"] > first["max_error"] / (first["dt_s"] / last["dt_s"]) ** 1.7:
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    return rows, stability_rows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows, growth = study()
    for name, table in (("grid_following.csv", rows), ("grid_following_stability.csv", growth)):
        with (args.out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in rows:
        print(f"{r['case']:22s} {r['quantity']:22s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    for r in growth:
        print(f"short-circuit ratio {r['short_circuit_ratio']:g}  dt {r['dt_s'] * 1e6:3g} us  growth rate "
              f"{r['growth_run']:7.2f} 1/s (eigenvalue {r['growth_eigenvalue']:7.2f}), frequency "
              f"{r['hz_run']:.1f} Hz (eigenvalue {r['hz_eigenvalue']:.1f})")
    print(f"Saved {args.out / 'grid_following.csv'} and {args.out / 'grid_following_stability.csv'}")


if __name__ == "__main__":
    main()
