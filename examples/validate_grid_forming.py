"""Check the grid-forming inverter against differential equations and against eigenvalues.

Run python examples/validate_grid_forming.py --out benchmark-run from the checkout.
The reference writes the same inverter as a system of differential equations for the
three phases, in amperes and volts. A Park transformation connects them with the controls.
SciPy solves the system with a tolerance of 1e-11. It has no fixed time step and shares
no code with the model of the package, which uses space vectors in per unit. On a strong
grid the eigenvalues of the linearized equations tell how fast an oscillation grows or
decays. docs/grid_forming.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from math import atan2, cos, degrees, hypot, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import root

import qtransient as qt
from validate_battery import cells
from validate_grid_following import GRID, STEPS, W, oscillation, straight

SHIFTS = 0.0, -2 * pi / 3, 2 * pi / 3
GROW, SWITCH = 5e-3, 1e-3  # s and ohm: the time constant of the limiter, and a closed switch of the package
ON, OFF = straight((0, 0), (20e-3, 1)), straight((0, 0))


def park(x, angle):
    """Shares of three phase values along and across a voltage that has this angle in phase a, as peak values."""
    return (2 / 3 * sum(value * sin(angle + shift) for value, shift in zip(x, SHIFTS)),
            2 / 3 * sum(value * cos(angle + shift) for value, shift in zip(x, SHIFTS)))


def phases(d, q, angle):
    """The three phase values that belong to these shares."""
    return [d * sin(angle + shift) + q * cos(angle + shift) for shift in SHIFTS]


class Case:
    """An inverter with a resistive load, and a resistance and inductance that lead to a grid or to ground.

    ``size`` holds the magnitude of the grid voltage of each phase in per unit and ``angle``
    its angle in degrees, as functions of time. Without ``size`` the branch is a load that a
    switch connects at the time ``closing``. ``load`` and ``fault`` are conductances from each
    terminal to ground, the second one as a function of time. ``battery`` holds the data of a
    DC side. An inverter on a grid joins its voltage, unless ``start_s`` is 0. Then both
    voltages rise together. All other values have the defaults of
    Circuit.add_grid_forming_inverter.
    """

    def __init__(self, *, end, branch, size=None, angle=OFF, closing=0.0, load=0.0, fault=OFF, p=OFF, battery=None,
                 rated_va=1e6, rated_v=480.0, x=0.15, r=0.005, b=0.05, damping=0.5, p_droop=0.01, q_droop=0.05,
                 filters=(0.01, 0.01, 0.01), loop_s=0.17, limit=1.2, current_s=1e-3, start_s=0.05, rise_s=0.05,
                 angle_deg=0.0):
        self.end, self.size, self.angle, self.closing = end, size, angle, closing
        self.va, self.line_v = rated_va, rated_v
        self.volts, self.amps = rated_v * sqrt(2 / 3), rated_va / rated_v * sqrt(2 / 3)  # peak values of a phase
        ohm = rated_v ** 2 / rated_va
        self.branch_r, self.branch_l = branch[0] * ohm, branch[1] * ohm / W
        self.load, self.fault, self.p, self.battery = load / ohm, fault, p, battery
        self.r, self.l, self.c, self.damping = r * ohm, x * ohm / W, b / ohm / W, damping * ohm
        reactance = 1 / (W * self.c)
        self.leak, self.fill = (part / (self.damping ** 2 + reactance ** 2) for part in (self.damping, reactance))
        self.p_droop, self.q_droop, self.filters, self.loop_s = p_droop, q_droop, filters, loop_s
        self.limit, self.current_s, self.start_s, self.rise_s = limit * self.amps, current_s, start_s, rise_s
        self.joins, self.first = bool(size) and start_s > 0, radians(angle_deg)
        self.shapes = *(size or ()), angle, fault, p
        self.options = dict(
            filter_x_pu=x, filter_r_pu=r, capacitor_pu=b, damping_pu=damping, p_droop_pu=p_droop, q_droop_pu=q_droop,
            p_filter_s=filters[0], q_filter_s=filters[1], voltage_filter_s=filters[2], voltage_loop_s=loop_s,
            current_limit_pu=limit, current_loop_s=current_s, start_s=start_s, rise_s=rise_s, angle_deg=angle_deg)
        #: Sizes of the states, for one relative tolerance.
        self.scale = np.array([self.amps] * 3 + [self.volts] * 3 + [self.amps] * 3 + [1.0] + [self.va] * 2
                              + [self.volts] * 2 + [1.0])
        if battery:
            volts = battery["volts"](battery["soc"])
            self.scale = np.r_[self.scale, self.va / volts, 0.01 * volts, volts, 1.0]

    # ------------------------------------------------------------- the package
    def circuit(self):
        """The same case for the package."""
        net = qt.Circuit("grid-forming inverter")
        for k, phase in enumerate("abc"):
            if self.size:
                wave = lambda t, k=k: self.grid(t)[k]
                wave.before_start = qt.sine(self.volts * self.size[k](0.0), 60, degrees(SHIFTS[k]) + self.angle(0.0))
                net.add_voltage_source(f"V{phase}", f"s{phase}", "0", wave, r_series=self.branch_r)
                net.add_inductor(f"L{phase}", f"s{phase}", phase, self.branch_l)
            else:
                net.add_switch(f"S{phase}", phase, f"s{phase}", on_ohm=SWITCH, closed=False)
                net.add_resistor(f"R{phase}", f"s{phase}", f"r{phase}", self.branch_r - SWITCH)
                net.add_inductor(f"L{phase}", f"r{phase}", "0", self.branch_l)
            if self.load:
                net.add_resistor(f"G{phase}", phase, "0", 1 / self.load)
            if self.fault is not OFF:
                net.add_switch(f"F{phase}", phase, "0", on_ohm=1 / max(map(self.fault, self.fault.times)), closed=False)
        if self.battery:
            data = self.battery
            net.add_battery("B", "battery", "0", open_circuit_v=data["volts"], capacity_ah=data["ah"], soc=data["soc"],
                            r_ohm=data["r_ohm"], rc=[data["rc"]], rise_s=data["rise"].times[-1])
            net.add_resistor("Rdc", "battery", "cable", data["cable"][0])
            net.add_inductor("Ldc", "cable", "plus", data["cable"][1])
            net.add_capacitor("Cdc", "plus", "0", data["farad"])
        return net.add_grid_forming_inverter(
            "G", ["a", "b", "c"], rated_va=self.va, rated_v=self.line_v, frequency_hz=60,
            p_w=lambda t: self.va * self.p(t), dc=("plus", "0") if self.battery else None, **self.options)

    def events(self):
        """The switch events of the load and of the fault."""
        closing = [] if self.size else [(self.closing, "S", True)]
        return [qt.SwitchEvent(t, name + phase, closed) for phase in "abc" for t, name, closed in
                (*closing, *((t, "F", self.fault(t) > 0) for t in self.fault.times[1::2]))]

    # ------------------------------------------------------------- the differential equations
    def grid(self, t):
        """Voltages of the grid without their common part, which drives no current."""
        volts = [self.volts * size(t) * sin(W * t + shift + radians(self.angle(t)))
                 for size, shift in zip(self.size, SHIFTS)]
        return [v - sum(volts) / 3 for v in volts]

    def terminals(self, y, t):
        """Voltages at the terminals from the currents, the capacitor voltages and the conductance to ground."""
        g = self.load + self.fault(t)
        return [(u + self.damping * (i - j)) / (1 + self.damping * g) for i, u, j in zip(y[:3], y[3:6], y[6:9])]

    def bridge(self, y, t, v, angle):
        """Speed, voltage of the bridge along and across the source and its share of the largest possible one."""
        i_d, i_q = park(y[:3], angle)
        v_d, v_q = park(v, angle)
        speed = W * (1 + self.p_droop * (self.p(t) - y[10] / self.va))
        source, more, x = y[13], y[14], speed * self.l
        drop_d, drop_q = self.r * i_d - x * i_q, self.r * i_q + x * i_d
        gain = self.current_s / self.l
        want_d = i_d + gain * (source - v_d - (1 + more) * drop_d)
        want_q = i_q + gain * (-v_q - (1 + more) * drop_q)
        fits = min(1.0, self.limit / max(hypot(want_d, want_q), 1e-30))
        e_d = v_d + drop_d + (fits * want_d - i_d) / gain
        e_q = v_q + drop_q + (fits * want_q - i_q) / gain
        share = 0.0
        if self.battery:
            most = max(y[17], 0.0) / sqrt(3)
            share = min(1.0, most / max(hypot(e_d, e_q), 1e-30))
            e_d, e_q = e_d * share, e_q * share
        needed = hypot(source - v_d, v_q) / (hypot(self.r, x) * self.limit) - 1
        return speed, e_d, e_q, hypot(v_d + source - e_d, v_q - e_q), max(needed, 0.0)

    def slopes(self, y, t, mode):
        """Time derivatives of all states.

        States: currents of the bridge, voltages of the capacitors and currents of the branch
        (three phases each), angle of the source against the rated frequency, measured active
        and reactive power and voltage, voltage of the source, growth of its reactance, then
        battery current, voltage of its RC pair, DC voltage and the charge that has left.
        ``mode`` is "waits", "rises" or "works".
        """
        v = self.terminals(y, t)
        i, u, j = y[:3], y[3:6], y[6:9]
        charge = [(a - b) / self.damping / self.c for a, b in zip(v, u)]
        if self.size:
            out = [(a - e - self.branch_r * k) / self.branch_l for a, e, k in zip(v, self.grid(t), j)]
        elif t > self.closing:
            out = [(a - self.branch_r * k) / self.branch_l for a, k in zip(v, j)]
        else:
            out = [0.0] * 3
        if mode == "waits":
            return [0.0] * 3 + charge + out + [0.0] * 6 + self.dc_side(y, t, 0.0)
        angle = W * t + y[9]
        speed, e_d, e_q, free, needed = self.bridge(y, t, v, angle)
        e = phases(e_d, e_q, angle)
        square = sum(a * a for a in v)
        p = sum(a * b for a, b in zip(v, i)) - self.leak * square
        q = ((v[1] - v[2]) * i[0] + (v[2] - v[0]) * i[1] + (v[0] - v[1]) * i[2]) / sqrt(3) + self.fill * square
        wanted = self.volts * (1 - self.q_droop * y[11] / self.va)
        rate = self.volts / self.rise_s if mode == "rises" else (wanted - y[12]) / self.loop_s
        return ([(a - b - self.r * k) / self.l for a, b, k in zip(e, v, i)] + charge + out
                + [speed - W, (p - y[10]) / self.filters[0], (q - y[11]) / self.filters[1],
                   (free - y[12]) / self.filters[2], rate, (needed - y[14]) / GROW]
                + self.dc_side(y, t, sum(a * b for a, b in zip(e, i))))

    def dc_side(self, y, t, power):
        """Battery, cable and capacitor. The bridge takes this power from the capacitor."""
        if not self.battery:
            return []
        data, (i_b, v_rc, v_dc, used) = self.battery, y[15:19]
        (r, c), (cable_r, cable_l) = data["rc"], data["cable"]
        behind = data["rise"](t) * data["volts"](data["soc"] - used)
        return [(behind - v_rc - (data["r_ohm"] + cable_r) * i_b - v_dc) / cable_l, (i_b - v_rc / r) / c,
                (i_b - (power / v_dc if power else 0.0)) / data["farad"], i_b / (3600 * data["ah"])]

    def solve(self, times, tolerance=1e-11, first=None):
        """What the package reports, at these times. It has the values from before a change of a switch.

        With the states ``first`` the bridge works from t = 0.
        """
        scale, out = self.scale, np.zeros((len(times), len(self.scale)))
        begin, until = self.start_s, self.start_s + (0.0 if self.joins else self.rise_s)
        if first is not None:
            begin = until = 0.0
        kinks = {0.0, times[-1], begin, until, self.closing, *(t for f in self.shapes for t in f.times)}
        if self.battery:
            kinks |= set(self.battery["rise"].times)
        ends = sorted(t for t in kinks if t <= times[-1])
        y, last = np.zeros(len(scale)) if first is None else first, None
        for start, end in zip(ends, ends[1:]):
            mode = "waits" if end <= begin else "rises" if end <= until else "works"
            if start == begin and first is None:
                y = self.joined(y, last, begin) if self.joins else np.r_[y[:9], self.first, y[10:]]
            # The functions of time are read inside the interval, so not beyond a jump.
            f = lambda t, y: np.array(self.slopes((y * scale).tolist(), min(max(t, start + 1e-12), end - 1e-12),
                                                  mode)) / scale
            last = solve_ivp(f, (start, end), y / scale, method="DOP853", rtol=tolerance, atol=tolerance,
                             max_step=1e-4, dense_output=True)
            if not last.success:
                raise ArithmeticError(last.message)
            now = (times > start + 1e-12) & (times <= end + 1e-12)
            if now.any():
                out[now] = (last.sol(times[now]) * scale[:, None]).T
            y = last.y[:, -1] * scale
        return self.reported(times, out, first is not None)

    def joined(self, y, last, t):
        """The states with which the bridge joins the voltage that it finds: its mean over the last half cycle."""
        halves = []
        for begin in (t - 1 / 60, t - 1 / 120):
            instants = np.linspace(begin, begin + 1 / 120, 2001)
            found = np.array([park(self.terminals((state * self.scale).tolist(), now), W * now)
                              for state, now in zip(last.sol(instants).T, instants)])
            halves.append(trapezoid(found, instants, axis=0) * 120)
        first, second = (atan2(q, d) for d, q in halves)
        size = hypot(*halves[1])
        y = y.copy()
        y[9] = second + (second - first) / 2
        y[10], y[11] = -1.5 * self.leak * size ** 2, 1.5 * self.fill * size ** 2
        y[12] = y[13] = size
        return y

    def reported(self, times, out, working):
        amps, volts, hz, bridge = [], [], [], []
        for t, state in zip(times, out.tolist()):
            t -= 1e-12
            v, on = self.terminals(state, t), working or t > self.start_s
            speed, e_d, e_q, *_ = self.bridge(state, t, v, W * t + state[9])
            amps.append([i - (a - u) / self.damping for i, a, u in zip(state[:3], v, state[3:6])])
            volts.append(v)
            hz.append((speed if on else W) / (2 * pi))
            bridge.append(sqrt(1.5) * hypot(e_d, e_q) if on else 0.0)
        found = dict(currents=np.array(amps).T, volts=np.array(volts).T, hz=np.array(hz), bridge=np.array(bridge),
                     delta=np.degrees(out[:, 9]), source=out[:, 13], more=out[:, 14])
        if self.battery:
            found.update(battery=out[:, 15], dc=out[:, 17])
        return found

    # ------------------------------------------------------------- small signals
    def operating_point(self, p):
        """Slopes in a frame that turns with the grid, where they are zero, and all states there at t = 0.

        The charge of a battery stays as it is.
        """
        two, own = np.array([[1, 0], [-0.5, sqrt(0.75)], [-0.5, -sqrt(0.75)]]), slice(9, 18 if self.battery else 15)
        scale = np.r_[np.repeat([self.amps, self.volts, self.amps], 2), self.scale[own]]

        def states(z):
            z = z * scale
            return np.r_[(two @ z[:6].reshape(3, 2).T).T.ravel(), z[6:], [0.0] * bool(self.battery)]

        def f(z):
            """Slopes of two components for each group of three phases, at the instant when both frames agree."""
            slopes, z = np.array(self.slopes(states(z).tolist(), 0.0, "works")), z * scale
            turning = 2 / 3 * slopes[:9].reshape(3, 3) @ two + W * z[:6].reshape(3, 2) @ np.array([[0, -1], [1, 0]])
            return np.r_[turning.ravel(), slopes[own]] / scale

        guess = np.r_[0, -p, 0, -1, 0, -p, p * hypot(self.branch_r, W * self.branch_l) / (self.volts / self.amps),
                      p, 0, 1, 1, 0]
        if self.battery:
            guess = np.r_[guess, p, 0, self.battery["volts"](self.battery["soc"]) / self.scale[17]]
        point = root(f, guess, tol=1e-13).x
        if not np.abs(f(point)).max() < 1e-6:
            raise ArithmeticError("no operating point")
        return f, point, states(point)

    def eigenvalues(self, p):
        """Eigenvalues in 1/s at the operating point with the power p."""
        (f, point, _), h = self.operating_point(p), 1e-5
        jacobian = np.column_stack([(f(point + h * e) - f(point - h * e)) / (2 * h) for e in np.eye(point.size)])
        return np.linalg.eigvals(jacobian)


# ----------------------------------------------------------------- the cases
def dip(depth):
    """Voltage of the grid that rises at the start and falls to ``depth`` for a tenth of a second."""
    return straight((0, 0), (20e-3, 1), (200e-3, 1), (205e-3, depth), (300e-3, depth), (305e-3, 1))


def impedance(scr, x_over_r=10.0):
    """Resistance and reactance of a grid with this short-circuit ratio, in per unit."""
    return 1 / scr / hypot(1, x_over_r), x_over_r / scr / hypot(1, x_over_r)


POWER = straight((0, 0), (60e-3, 0), (80e-3, 0.8))
SHORT = 200.01234e-3, 260.03456e-3, 50.0  # s, s, S: the terminals are shorted between two samples
LOAD = 1.6, 1.2  # per unit: 0.4 per unit of active and 0.3 of reactive power at rated voltage
BATTERY = dict(volts=cells, ah=0.5, soc=0.13, r_ohm=10e-3, rc=(5e-3, 4.0), cable=(1e-3, 30e-6), farad=10e-3,
               rise=straight((0, 0), (5e-3, 1)))
CASES = {
    "island with a short circuit": Case(end=0.36, start_s=0.0, branch=LOAD, closing=120e-3, load=0.4, fault=straight(
        (0, 0), (SHORT[0], 0), (SHORT[0], SHORT[2]), (SHORT[1], SHORT[2]), (SHORT[1], 0))),
    "sag with a phase jump": Case(end=0.4, branch=impedance(5), size=(dip(0.4),) * 3, p=POWER, p_droop=0.03,
                                  angle=straight((0, 40), (200e-3, 40), (205e-3, 20), (300e-3, 20), (305e-3, 40))),
    "sag of one phase": Case(end=0.4, branch=impedance(5), size=(dip(0.3), ON, ON), p=POWER, p_droop=0.03),
    "island with an almost empty battery": Case(end=0.3, branch=LOAD, closing=150e-3, load=0.4, battery=BATTERY),
}
QUANTITIES = {"currents": ("phase current", "A"), "volts": ("voltage", "V"), "hz": ("frequency", "Hz"),
              "bridge": ("bridge voltage", "V"), "dc": ("DC voltage", "V"), "battery": ("battery current", "A")}


def reported(run, times):
    """What the package gives at these times, like Case.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    volts, signal = np.array([run.v(phase) for phase in "abc"])[:, k], lambda name: run.signals["G." + name][k]
    found = dict(currents=np.array([run.i("G." + phase) for phase in "abc"])[:, k], volts=volts - volts.mean(axis=0),
                 hz=signal("hz"), bridge=signal("e"))
    if "G.m" in run.signals:
        found.update(battery=run.i("B")[k], dc=run.v("plus")[k])
    return found


def rows(steps=STEPS, cases=CASES):
    """Largest errors of the package against the differential equations."""
    out = []
    for name, case in cases.items():
        times = GRID * np.arange(1, round(case.end / GRID) + 1)
        exact = case.solve(times)
        for dt in steps:
            run = qt.simulate(case.circuit(), dt, case.end, events=case.events())
            for key, ours in reported(run, times).items():
                quantity, unit = QUANTITIES[key]
                out.append(dict(case=name, reference="differential equations", quantity=quantity, unit=unit, dt_s=dt,
                                max_error=float(np.abs(ours - exact[key]).max()), peak=float(np.abs(exact[key]).max()),
                                solves=run.solver["solves"]))
    return out


# ------------------------------------------------------------- a strong grid
FILTERS = (2e-3, 3e-3, 5e-3, 10e-3)  # s, time constants of the power measurement


def strong_grid(p_filter_s, scr=20.0):
    """A droop of 5 %. The power rises smoothly, and a small jump of its set-point starts an oscillation."""
    def power(t):
        x = min(max((t - 60e-3) / 60e-3, 0.0), 1.0)
        return 0.5 * x * x * (3 - 2 * x) + (1e-3 if t > 170e-3 - 1e-9 else 0.0)
    power.times = (60e-3, 120e-3, 170e-3)
    return Case(end=0.25, branch=impedance(scr), size=(ON,) * 3, p=power, p_droop=0.05,
                filters=(p_filter_s, 0.01, 0.01))


def stability_rows(steps=STEPS, filters=FILTERS):
    """Growth rates and frequencies of the oscillation on a strong grid, from eigenvalues and from runs."""
    out = []
    for p_filter_s in filters:
        case = strong_grid(p_filter_s)
        still = Case(end=1.0, branch=impedance(20.0), size=(straight((0, 1)),) * 3, p=straight((0, 0.501)),
                     p_droop=0.05, filters=(p_filter_s, 0.01, 0.01))
        modes = still.eigenvalues(0.501)
        exact = max(modes[modes.imag > 200], key=lambda s: s.real)
        for dt in steps:
            run, every = qt.simulate(case.circuit(), dt, case.end), round(500e-6 / dt)
            late = slice(round(180e-3 / dt), None, every)
            ours = oscillation(run.t[late], run.signals["G.hz"][late], exact)
            out.append(dict(p_filter_s=p_filter_s, dt_s=dt, growth_eigenvalue=exact.real, growth_run=ours.real,
                            hz_eigenvalue=exact.imag / (2 * pi), hz_run=ours.imag / (2 * pi)))
    return out


def study():
    """Rows for both files. Raise an error if a result is not second order in the time step."""
    table = rows()
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in table):
        first, *_, last = (r for r in table if (r["case"], r["quantity"]) == key)
        # Second order would divide the error by the square of this ratio.
        if last["max_error"] > first["max_error"] / (first["dt_s"] / last["dt_s"]) ** 1.7:
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    return table, stability_rows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table, growth = study()
    for name, part in (("grid_forming.csv", table), ("grid_forming_stability.csv", growth)):
        with (args.out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(part[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in part)
    for r in table:
        print(f"{r['case']:36s} {r['quantity']:16s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    for r in growth:
        print(f"power filter {r['p_filter_s'] * 1e3:3g} ms  dt {r['dt_s'] * 1e6:3g} us  growth rate "
              f"{r['growth_run']:7.2f} 1/s (eigenvalue {r['growth_eigenvalue']:7.2f}), frequency "
              f"{r['hz_run']:.1f} Hz (eigenvalue {r['hz_eigenvalue']:.1f})")
    print(f"Saved {args.out / 'grid_forming.csv'} and {args.out / 'grid_forming_stability.csv'}")


if __name__ == "__main__":
    main()
