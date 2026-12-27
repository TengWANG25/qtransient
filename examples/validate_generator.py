"""Check the synchronous generator against differential equations.

Run python examples/validate_generator.py --out benchmark-run from the checkout. The
reference describes the machine by its windings: three phases of the stator and the
windings of the rotor, whose inductances change with the angle of the rotor. Together
with the network, the exciter and the governor they form one system of differential
equations, which SciPy solves with a tolerance of 1e-11 and without a fixed time step.
It stops at every instant at which a control reaches or leaves a limit. The model of the
package works in the coordinates of the rotor instead, and the two share no code.
docs/synchronous_generator.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from math import degrees, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import qtransient as qt
from validate_grid_following import straight

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
GRID = 100e-6  # results are compared at instants that all steps share
W = 2 * pi * 60.0
PHASES = "abc"
AXES = 2 * pi / 3 * np.arange(3)  # directions of the three phases
MARGIN = 1e-11  # a control passes its limit by this much before it counts

#: Generator with salient poles for a diesel engine. Our choice, close to data sheets
GENSET = dict(rated_va=2.5e6, rated_v=480.0, poles=4, xd_pu=2.75, xq_pu=1.65, xd1_pu=0.18, xd2_pu=0.13, xq2_pu=0.22,
              xl_pu=0.08, ra_pu=0.008, td10_s=3.2, td20_s=0.02, tq20_s=0.10, inertia_s=1.1)
#: Turbine generator with a round rotor, from P. Kundur, Power System Stability and Control
TURBINE = dict(rated_va=555e6, rated_v=24e3, poles=2, xd_pu=1.81, xq_pu=1.76, xd1_pu=0.30, xq1_pu=0.65, xd2_pu=0.23,
               xq2_pu=0.25, xl_pu=0.15, ra_pu=0.003, td10_s=8.0, tq10_s=1.0, td20_s=0.03, tq20_s=0.07, inertia_s=3.5)


class Branch:
    """Resistances and reactances in series from the terminals to ground, to sources, or from one phase to another.

    ``phases`` is "abc" for one from each phase, "a" for one from phase a to ground, and "bc" for one
    from phase b to phase c. They are there from the time ``on``. ``sizes`` holds the magnitudes of the
    sources of the three phases as functions of time. All values are in per unit of the machine.
    """

    def __init__(self, r, x, on=0.0, phases="abc", sizes=()):
        self.r, self.x, self.on, self.phases, self.sizes = r, x, on, phases, sizes
        self.ends = [("b", "c")] if phases == "bc" else [(phase, "0") for phase in phases]
        self.leaves = np.array([[(phase == near) - (phase == far) for near, far in self.ends] for phase in PHASES])

    def source(self, t):
        """Voltages at the far ends."""
        if not self.sizes:
            return np.zeros(len(self.ends))
        return np.array([size(t) for size in self.sizes]) * np.sin(W * t - AXES)


class Plant:
    """An unloaded generator, to which branches are connected.

    ``power`` is the mechanical power or the load reference of the governor in per unit, as a
    function of time. With ``x0``, the zero sequence reactance, the star point is grounded.
    """

    def __init__(self, data, branches, end, exciter=None, governor=None, power=straight((0, 0), (1, 0)), x0=None):
        self.data, self.branches, self.end, self.x0 = data, branches, end, x0
        self.exciter, self.governor, self.power = exciter, governor, power
        self.aim = 1 + 1 / exciter.k if exciter else 0.0  # set-point that gives rated voltage at no load
        self.more = 0.0  # mechanical power beyond ``power``, which covers the losses of the stator
        self.volts, self.amps = data["rated_v"] * sqrt(2 / 3), data["rated_va"] / data["rated_v"] * sqrt(2 / 3)
        self.nm = data["rated_va"] / W * data["poles"] / 2
        self.stops = {}  # which limits hold: -1, 0 or 1

        # The rotor has windings in its d axis and in its q axis. Inductances in seconds, all else in per unit
        xl = data["xl_pu"]
        core = data["xd_pu"] - xl, data["xq_pu"] - xl
        steps_d = [("xd1_pu", "td10_s"), ("xd2_pu", "td20_s")]
        steps_q = [("xq1_pu", "tq10_s")] * ("xq1_pu" in data) + [("xq2_pu", "tq20_s")]
        d, q = ([(data[x] - xl, data[seconds]) for x, seconds in steps] for steps in (steps_d, steps_q))
        windings = [*self.windings(core[0], d), *self.windings(core[1], q)]
        self.axis = np.array([0] * len(d) + [1] * len(q))  # of each winding of the rotor
        self.core = np.array(core) / W
        self.mutual = self.core[self.axis]
        self.leak = (xl * np.eye(3) + ((xl if x0 is None else x0) - xl) / 3) / W
        self.rotor_l = np.diag([x / W for x, _ in windings]) + (self.axis[:, None] == self.axis) * self.mutual
        self.rotor_r = np.array([r for _, r in windings])

    @staticmethod
    def windings(core, steps):
        """Leakage reactances and resistances of the windings of one axis.

        With each winding the reactance of the axis without the leakage falls to the next value. The
        time constant of the winding holds while the ones before it are short-circuited.
        """
        out, before = [], core
        for after, seconds in steps:
            x = before * after / (before - after)
            out.append((x, (x + before) / (W * seconds)))
            before = after
        return out

    # --------------------------------------------------------------- the same case for the package
    def circuit(self):
        net, ohm = qt.Circuit("generator"), self.volts / self.amps
        for n, branch in enumerate(self.branches):
            for k, (near, far) in enumerate(branch.ends):
                if branch.sizes:
                    far, wave = f"e{n}{k}", lambda t, k=k, b=branch: self.volts * b.source(t)[k]
                    wave.before_start = qt.sine(self.volts * branch.sizes[k](0.0), 60, -degrees(AXES[k]))
                    net.add_voltage_source(f"E{n}{k}", far, "0", wave)
                net.add_switch(f"R{n}{k}", near, f"m{n}{k}", on_ohm=branch.r * ohm, closed=not branch.on)
                net.add_inductor(f"L{n}{k}", f"m{n}{k}", far, branch.x * ohm / W)
        star = {} if self.x0 is None else dict(neutral="0", x0_pu=self.x0)
        return net.add_synchronous_generator(
            "G", list(PHASES), frequency_hz=60, **self.data, exciter=self.exciter, governor=self.governor,
            p_w=lambda t: self.data["rated_va"] * self.power(t), **star)

    def run(self, dt, end=None, **options):
        events = [qt.SwitchEvent(branch.on, f"R{n}{k}", True) for n, branch in enumerate(self.branches) if branch.on
                  for k in range(len(branch.ends))]
        return qt.simulate(self.circuit(), dt, end or self.end, events=events, **options)

    # ------------------------------------------------------------------------------ the reference
    def loops(self, branch):
        """Currents of a branch from as many of them as are free. Without a neutral two of three phases are."""
        if self.x0 is None and branch.phases == "abc":
            return np.array([[1, 0], [0, 1], [-1, -1]])
        return np.eye(len(branch.ends))

    def slopes(self, t, y, on):
        """Derivatives of all states, and what the package reports.

        The states are the currents in the rotor, the angle of its d axis, its speed, the exciter,
        the governor and the turbine. Then come the currents of the branches.
        """
        n, data = len(self.axis), self.data
        rotor, (angle, speed, measured, lead, efd, valve, turbine), loop = y[:n], y[n:n + 7], y[n + 7:]
        loops = np.hstack([np.zeros((3, 0)), *(branch.leaves @ self.loops(branch) for branch in on)])
        amps = loops @ loop  # out of the machine
        d, q = np.cos(AXES - angle), np.sin(AXES - angle)  # share of each phase in both axes
        stator_l = self.leak + 2 / 3 * (self.core[0] * np.outer(d, d) + self.core[1] * np.outer(q, q))
        turned = 2 / 3 * (self.core[0] - self.core[1]) * (np.outer(d, q) + np.outer(q, d))  # its derivative
        both = self.mutual * np.where(self.axis == 0, d[:, None], q[:, None])  # stator against rotor
        moved = self.mutual * np.where(self.axis == 0, q[:, None], -d[:, None])

        # Voltages apart from those that change the currents. Inside and outside must agree in every loop
        inner = W * speed * (moved @ rotor - turned @ amps) - data["ra_pu"] * amps
        field = np.zeros(n)
        field[0] = efd * self.rotor_r[0] / (W * self.core[0])
        push = [field - self.rotor_r * rotor + 2 / 3 * W * speed * moved.T @ amps]
        matrix = np.block([[self.rotor_l, -2 / 3 * both.T @ loops], [-loops.T @ both, loops.T @ stator_l @ loops]])
        k = n
        for branch in on:
            free = self.loops(branch)
            own = slice(k, k + free.shape[1])
            push.append(free.T @ (branch.leaves.T @ inner - branch.source(t) - branch.r * free @ y[7:][own]))
            matrix[own, own] += branch.x / W * free.T @ free
            k = own.stop
        change = np.linalg.solve(matrix, np.concatenate(push))

        volts = both @ change[:n] - stator_l @ loops @ change[n:] + inner
        shift = sum(branch.source(t).mean() for branch in on) if self.x0 is None else 0.0  # of an isolated star point
        torque = 2 / 3 * W * (amps @ moved @ rotor - amps @ turned @ amps / 2)
        rates, power, drive, opening = [0.0] * 5, self.power(t) + self.more, 0.0, 0.0
        if self.exciter:
            avr, size = self.exciter, sqrt(2 / 3 * max(volts @ volts - 3 * volts.mean() ** 2, 0.0))
            error = self.aim - (measured if avr.tr_s else size)
            drive = avr.k * (lead + avr.ta_tb * (error - lead)) - efd
            rates[:3] = ((size - measured) / avr.tr_s if avr.tr_s else 0.0, (error - lead) / avr.tb_s,
                         0.0 if self.stops["efd"] else drive / avr.te_s)
        if self.governor:
            gov, faster = self.governor, speed - 1
            opening = power - faster / gov.r_pu - valve
            rates[3:] = 0.0 if self.stops["valve"] else opening / gov.t1_s, (valve - turbine) / gov.t3_s
            power = turbine + gov.t2_s / gov.t3_s * (valve - turbine) - gov.dt_pu * faster
        turning = (power / speed - torque - data.get("damping_pu", 0.0) * (speed - 1)) / (2 * data["inertia_s"])
        slopes = np.concatenate([change[:n], [W * speed, turning], rates, change[n:]])
        return slopes, {"amps": self.amps * amps, "volts": self.volts * (volts + shift), "efd": efd,
                        "torque": self.nm * torque, "speed": speed * 120 * 60 / data["poles"],
                        "power": power * data["rated_va"], "drives": {"efd": drive, "valve": opening}}

    def watch(self, t, y, on):
        """Set which limits hold from now on. Return functions that fall to zero when this ends."""
        n, limits = len(self.axis), []
        if self.exciter:
            limits.append(("efd", n + 4, self.exciter.emin_pu, self.exciter.emax_pu))
        if self.governor:
            limits.append(("valve", n + 5, self.governor.vmin_pu, self.governor.vmax_pu))
        self.stops = dict.fromkeys(("efd", "valve"), 0)
        events, drives = [], lambda t, y: self.slopes(t, y, on)[1]["drives"]
        for name, k, low, high in limits:
            side = 1 if y[k] >= high else -1 if y[k] <= low else 0
            if side * drives(t, y)[name] > 0:
                y[k] = high if side > 0 else low
                self.stops[name] = side
                events.append(lambda t, y, side=side, name=name: side * drives(t, y)[name] + MARGIN)
            else:
                events += [lambda t, y, k=k, high=high: high - y[k] + MARGIN,
                           lambda t, y, k=k, low=low: y[k] - low + MARGIN]
        for event in events:
            event.terminal, event.direction = True, -1
        return events

    def first(self):
        """The states at t = 0 and the branches whose currents they contain. The machine turns without a load."""
        rotor = np.zeros(len(self.axis))
        rotor[0] = 1 / (W * self.core[0])  # rated voltage at no load, and phase a begins with a voltage of zero
        return np.r_[rotor, pi, 1.0, 1.0, 1 / self.exciter.k if self.exciter else 0.0, 1.0, 0.0, 0.0], []

    def solve(self, times, tolerance=1e-11):
        """What the package reports, at these times."""
        kinks = {0.0, times[-1], *self.power.times, *(branch.on for branch in self.branches),
                 *(t for branch in self.branches for size in branch.sizes for t in size.times)}
        kinks = sorted(t for t in kinks if t <= times[-1])
        (y, on), rows = self.first(), []
        for begin, end in zip(kinks, kinks[1:]):
            for branch in self.branches:
                if branch.on == begin and branch not in on:
                    on, y = [*on, branch], np.r_[y, np.zeros(self.loops(branch).shape[1])]
            t = begin
            while t < end:
                s = solve_ivp(lambda t, y: self.slopes(t, y, on)[0], (t, end), y, method="DOP853", rtol=tolerance,
                              atol=tolerance, dense_output=True, events=self.watch(t, y, on))
                rows += [self.slopes(time, s.sol(time), on)[1] for time in times[(times > t) & (times <= s.t[-1])]]
                t, y = s.t[-1], s.y[:, -1]
        return {key: np.array([row[key] for row in rows]).T for key in rows[0] if key != "drives"}


def found(run, times):
    """What the package gives at these times, like Plant.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    return {"amps": np.array([run.i(f"G.{phase}")[k] for phase in PHASES]),
            "volts": np.array([run.v(phase)[k] for phase in PHASES]),
            "speed": run.signals["G.rpm"][k], "torque": run.signals["G.torque"][k],
            "efd": run.signals["G.efd"][k], "power": run.signals["G.pm"][k]}


# ----------------------------------------------------------------------------------------- the cases
CASES = {
    "short circuit of two phases": Plant(GENSET, [Branch(0.04, 0.04, on=0.02, phases="bc")], end=0.3),
    "standby set picks up load": Plant(
        GENSET, [Branch(1.5, 0.6, on=0.05), Branch(2.0, 1.2, on=0.6)], end=1.2, exciter=qt.SEXS(k=200, tb_s=5),
        governor=qt.TGOV1(r_pu=0.05, t1_s=0.1, t2_s=0.2, t3_s=0.4, vmax_pu=1.1)),
    "sag on an infinite bus": Plant(
        TURBINE, [Branch(0.02, 0.3, sizes=(straight((0, 1), (1.0, 1), (1.005, 0.4), (1.15, 0.4), (1.155, 1)),) * 3)],
        end=2.0, exciter=qt.SEXS(k=200, emin_pu=0), power=straight((0, 0), (0.1, 0), (0.6, 0.8))),
}
QUANTITIES = {"amps": ("phase current", "A"), "volts": ("voltage", "V"), "torque": ("torque", "N m"),
              "speed": ("speed", "rpm"), "efd": ("field voltage", "per unit"), "power": ("turbine power", "W")}


def shown(case):
    """The quantities that change in this case."""
    fixed = {"efd": not case.exciter, "power": not case.governor}
    return {key: value for key, value in QUANTITIES.items() if not fixed.get(key)}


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
                         solves=run.solver["solves"]) for key, (quantity, unit) in shown(case).items()]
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
    with (args.out / "generator.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:28s} {r['quantity']:14s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    print(f"Saved {args.out / 'generator.csv'}")


if __name__ == "__main__":
    main()
