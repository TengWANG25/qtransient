"""Check the operating points at which generators, motors and inverters begin with start="steady".

Run python examples/validate_power_flow_start.py --out benchmark-run from the checkout. It needs
PYPOWER for the data of the IEEE networks. There are three checks:

* Networks with up to 54 generators against power flows for phasors, by Newton's method. This
  solver is a part of the package, but it shares no code with the start of a run.
* A fault 10 ms after the start against differential equations, for each device on a grid. The
  references are those of the other validation scripts. Here they begin at an equilibrium of
  their own equations, which SciPy finds. So an error in any state of the package at t = 0 shows
  in the whole run.
* How far a run moves away from its first cycle within a second, without any disturbance.

docs/steady_start.md explains the results.
"""
from __future__ import annotations

import argparse
import csv
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import root

import qtransient as qt
import two_area_system as two
import validate_generator
import validate_grid_following
import validate_grid_forming
import validate_motor
from qtransient import powerflow as pf
from validate_grid_following import TURN, straight

STEPS = (50e-6, 20e-6, 10e-6, 5e-6)
GRID = 100e-6  # results are compared at instants that all steps share
W, PHASES = 2 * pi * 60, "abc"
FAULT = 10e-3, 60e-3  # s, begin and end


# --------------------------------------------------------------------------- against power flows
def turned(run, node, volts):
    """Voltage of three nodes at t = 0 as a phasor in per unit, whose angle counts from a cosine."""
    a, b, c = (run.v(f"{node}{phase}")[0] for phase in PHASES)
    return 2 / 3 * (a + b * TURN + c / TURN) / (volts * sqrt(2 / 3))


def ieee(number):
    """An IEEE network from PYPOWER as a circuit, and its power flow.

    The branches are pi sections with their taps at 1, and the loads are impedances that take their
    power at the voltage of the power flow. Every bus that holds its voltage has one generator.
    """
    from pypower import api as pp

    ppc = {key: value.copy() if isinstance(value, np.ndarray) else value
           for key, value in getattr(pp, f"case{number}")().items()}
    ppc["branch"][:, 8:10] = 0
    base, volts = ppc["baseMVA"] * 1e6, 1e3  # one voltage for all buses
    ohm, flow = volts ** 2 / base, pf.newton_power_flow(pf.from_ppc(ppc, "case"), tol=1e-11)
    size = dict(zip(flow.bus.tolist(), flow.vm))
    shunt = {int(row[0]): complex(row[2] / size[int(row[0])] ** 2 + row[4],
                                  row[5] - row[3] / size[int(row[0])] ** 2) * 1e6 / base for row in ppc["bus"]}
    net = qt.Circuit(f"{number}-bus network")
    for n, (a, c, r, x, b, *_) in enumerate(ppc["branch"]):
        a, c = int(a), int(c)
        shunt[a], shunt[c] = shunt[a] + 0.5j * b, shunt[c] + 0.5j * b
        for phase in PHASES:
            near = f"{a}{phase}"
            if r:
                net.add_resistor(f"R{n}{phase}", near, f"m{n}{phase}", r * ohm)
                near = f"m{n}{phase}"
            net.add_inductor(f"L{n}{phase}", near, f"{c}{phase}", x * ohm / W)
    for bus, y in shunt.items():
        for phase in PHASES:
            if y.real:
                net.add_resistor(f"G{bus}{phase}", f"{bus}{phase}", "0", ohm / y.real)
            if y.imag > 0:
                net.add_capacitor(f"B{bus}{phase}", f"{bus}{phase}", "0", y.imag / ohm / W)
            elif y.imag:
                net.add_inductor(f"B{bus}{phase}", f"{bus}{phase}", "0", -ohm / y.imag / W)
    slack, held = int(ppc["bus"][ppc["bus"][:, 1] == 3][0, 0]), {}
    for bus, p, _, _, _, v, *_ in ppc["gen"]:
        held[int(bus)] = held.get(int(bus), (0.0,))[0] + 1e6 * p, v
    for bus, (p_w, v_pu) in held.items():
        rated = dict(rated_va=1e9 if bus == slack else max(1.25 * abs(p_w), 100e6), rated_v=volts)
        net.add_synchronous_generator(f"G{bus}", [f"{bus}{phase}" for phase in PHASES], inertia_s=5, v_pu=v_pu,
                                      p_w=None if bus == slack else p_w, **{**two.MACHINE, **rated})
    return net, flow, dict.fromkeys(size, volts), slack


def two_areas():
    """The two-area system with pi sections for all lines, as in the power flow."""
    kv = {bus: 20e3 if bus in two.UNITS else two.KV for bus in range(1, 12)}
    return two.build_circuit(waves=False), two.power_flow(), kv, two.SLACK


def flow_rows(steps=STEPS):
    """Largest differences of all bus voltages at t = 0 from those of the power flow."""
    cases = {"two areas": two_areas, **{f"IEEE {n}-bus": lambda n=n: ieee(n) for n in (14, 39, 118)}}
    for name, build in cases.items():
        net, flow, base, slack = build()
        exact = dict(zip(flow.bus.tolist(), flow.vm * np.exp(1j * np.radians(flow.va))))
        for dt in steps:
            run = qt.simulate(net, dt, dt, start="steady")
            found = {bus: turned(run, bus, volts) for bus, volts in base.items()}
            # Wye-delta transformers shift the generators of the two areas by 30 degrees
            shifted = {bus: found[bus] * (np.exp(1j * pi / 6) if base[bus] < base[slack] + 1 and name == "two areas"
                                          else 1) for bus in found}
            back = exact[slack] / shifted[slack] * abs(shifted[slack] / exact[slack])
            ratio = np.array([shifted[bus] * back / exact[bus] for bus in found])
            for quantity, unit, value in (("voltage", "per unit", np.abs(np.abs(ratio) - 1).max()),
                                          ("angle", "degrees", np.abs(np.degrees(np.angle(ratio))).max())):
                yield dict(case=name, reference="power flow", quantity=quantity, unit=unit, dt_s=dt, max_error=value,
                           peak=1.0 if quantity == "voltage" else np.ptp(flow.va))


# ------------------------------------------------------------------ against differential equations
def advance(loops):
    """Derivatives by the angle for the currents of phases a and b, in pairs, while all three turn."""
    a, b = np.reshape(loops, (-1, 2)).T
    return np.column_stack([-a - 2 * b, 2 * a + b]) / sqrt(3)


def found_root(f, guess):
    """A root of f, which is checked."""
    point = root(f, guess, tol=1e-13).x
    if not np.abs(f(point)).max() < 1e-9:
        raise ArithmeticError("no equilibrium")
    return point


class Generator(validate_generator.Plant):
    """A generator on a grid that begins with its power, at rated voltage."""

    module = validate_generator

    def first(self):
        n, on, power = len(self.axis), list(self.branches), self.power(0.0)
        self.stops = dict.fromkeys(("efd", "valve"), 0)

        def states(z):
            efd, drive = z[n + 3:]
            self.aim, self.more = 1 + efd / self.exciter.k, drive - power
            return np.r_[z[:n + 1], 1.0, 1.0, efd / self.exciter.k, efd, drive, drive, z[n + 1:n + 3]]

        def f(z):
            y = states(z)
            slopes, shown = self.slopes(0.0, y, on)
            volts, amps = shown["volts"] / self.volts, shown["amps"] / self.amps
            turning = slopes[-2:] / W - advance(y[-2:]).ravel()
            return np.r_[slopes[:n], slopes[n + 1], turning, 2 / 3 * volts @ volts - 1, 2 / 3 * volts @ amps - power]

        guess = np.r_[2 / (W * self.core[0]), np.zeros(n - 1), pi + 1, 0, -power * sqrt(0.75), 2, power]
        return states(found_root(f, guess)), on

    def exact(self, times):
        return self.solve(times)

    def run(self, dt, end=None):
        return super().run(dt, end, start="steady")


class Motor(validate_motor.Plant):
    """A motor on a grid that begins with its load."""

    module = validate_motor

    def __init__(self, **data):
        super().__init__(**data)
        self.near, self.speed = self.speed, True  # the speed at rated voltage is only a first guess

    def first(self):
        load, count = self.load[0][1], len(self.fixed)

        def f(z):
            slopes = np.array(self.slopes(0.0, np.r_[z[:-1] * self.amps, 0.0, z[-1]], load, False))
            speeds = np.r_[1.0, np.full(count // 2 - 1, 1 - z[-1])]  # of the currents in every winding
            return np.r_[slopes[:-2] / (W * self.amps) - (speeds[:, None] * advance(z[:-1])).ravel(), slopes[-1]]

        # The stator takes 0.8 per unit, the cages carry the same current back
        guess = np.outer(np.r_[1.0, np.full(count // 2 - 1, -1 / (count // 2 - 1))], 0.8 * np.array([1, -0.5]))
        point = found_root(f, np.r_[guess.ravel(), self.near])
        return np.r_[point[:-1] * self.amps, 0.0, point[-1]]

    def exact(self, times):
        return self.solve(times)

    def run(self, dt, end=None):
        return super().run(dt, end, start="steady")


class Following(validate_grid_following.Case):
    """A grid-following inverter that begins with both powers."""

    module = validate_grid_following

    def exact(self, times):
        first = self.eigenvalues(self.p(0.0), self.q(0.0))[0]
        return self.solve(times, waits=False, first=first)

    def run(self, dt, end=None):
        return qt.simulate(self.circuit(), dt, end or self.end, start="steady")


class Forming(validate_grid_forming.Case):
    """A grid-forming inverter on a grid that begins with its power."""

    module = validate_grid_forming

    def exact(self, times):
        return self.solve(times, first=self.operating_point(self.p(0.0))[2])

    def run(self, dt, end=None):
        return qt.simulate(self.circuit(), dt, end or self.end, start="steady")


def sag(depth):
    begin, end = FAULT
    return straight((0, 1), (begin, 1), (begin + 1e-3, depth), (end, depth), (end + 1e-3, 1))


ON = straight((0, 1))
BATTERY = {**validate_grid_forming.BATTERY, "soc": 0.5, "rise": straight((0, 1))}
CASES = {
    "synchronous generator": Generator(
        validate_generator.TURBINE, [validate_generator.Branch(0.02, 0.3, sizes=(sag(0.4),) * 3)], end=0.3,
        exciter=qt.SEXS(emin_pu=-10, emax_pu=10), governor=qt.TGOV1(), power=straight((0, 0.8))),
    "induction motor": Motor(**validate_motor.MEDIUM, end=0.3, size=(ON, sag(0.4), sag(0.4)), speed=True,
                             load=[(0.0, lambda speed: 0.8 * speed ** 2)], grid_va=10e6, x_over_r=10.0),
    "grid-following inverter": Following(end=0.2, size=(sag(0.5),) * 3, p=straight((0, 0.8)), q=straight((0, 0.2)),
                                         angle=straight((0, 0), (FAULT[0], 0), (FAULT[0] + 1e-3, -20))),
    "grid-forming inverter with a battery": Forming(
        end=0.2, branch=validate_grid_forming.impedance(5), size=(sag(0.4),) * 3, p=straight((0, 0.8)), p_droop=0.03,
        battery=BATTERY, start_s=0.0),
}


def fault_rows(steps=STEPS, cases=CASES):
    """Largest errors of the package in runs with a fault right after the start."""
    for name, case in cases.items():
        times, module = GRID * np.arange(1, round(case.end / GRID) + 1), case.module
        exact, quantities = case.exact(times), dict(getattr(module, "QUANTITIES", FOLLOWING))
        for dt in steps:
            ours = (module.found if hasattr(module, "found") else module.reported)(case.run(dt), times)
            for key, (quantity, unit) in quantities.items():
                if key in ours:
                    yield dict(case=name, reference="differential equations", quantity=quantity, unit=unit, dt_s=dt,
                               max_error=np.abs(ours[key] - exact[key]).max(), peak=np.abs(exact[key]).max())


FOLLOWING = {"currents": ("phase current", "A"), "volts": ("voltage", "V"), "hz": ("frequency", "Hz"),
             "bridge": ("bridge voltage", "V")}


# ---------------------------------------------------------------------------- without a disturbance
def grid(load=None, volts=480.0, rated_va=1e6):
    """A grid of 10 MVA. ``load`` is a resistor from phase a to phase b."""
    net, ohm = qt.Circuit("grid"), volts ** 2 / 10e6
    for phase, angle in zip(PHASES, (0, -120, 120)):
        wave = qt.sine(volts * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", wave, r_series=ohm / 10)
        net.add_inductor(f"L{phase}", f"s{phase}", phase, ohm / W)
        net.add_resistor(f"R{phase}", phase, "0", volts ** 2 / (0.1 * rated_va))
    return net.add_resistor("uneven", "a", "b", load) if load else net


SMALL = dict(rated_va=1e6, rated_v=480, frequency_hz=60)
MOTOR = dict(poles=4, stator_r_pu=0.066, stator_x_pu=0.046, magnetizing_x_pu=3.86, rotor_r_pu=0.298, rotor_x_pu=0.122,
             second_cage_pu=(0.018, 0.105), inertia_s=0.2653, load_pu=0.8, running=True)
JOIN = {
    "synchronous generator": lambda net: net.add_synchronous_generator(
        "D", list(PHASES), **{**two.MACHINE, "rated_va": 1e6, "rated_v": 480}, inertia_s=2, p_w=0.8e6,
        exciter=qt.SEXS(), governor=qt.TGOV1()),
    "induction motor": lambda net: net.add_induction_motor("D", list(PHASES), **SMALL, **MOTOR),
    "grid-following inverter": lambda net: net.add_grid_following_inverter("D", list(PHASES), **SMALL, p_w=0.8e6),
    "grid-forming inverter": lambda net: net.add_grid_forming_inverter("D", list(PHASES), **SMALL, p_w=0.8e6),
}


def still_rows(cycles=60, steps=400):
    """How far the peak of the currents in each cycle is from that of the last one."""
    uneven = 480 ** 2 / 0.2e6  # 200 kW between two phases
    cases = {(name, balance): (join(grid(load)), [f"D.{phase}" for phase in PHASES]) for name, join in JOIN.items()
             for balance, load in (("balanced", None), ("unbalanced", uneven))}
    for load in (0.4, 0.8):
        air = grid(volts=240 * sqrt(3))
        for phase in PHASES:
            air.add_single_phase_motor(f"D.{phase}", (phase, "0"), rated_va=3.5e3, rated_v=240, frequency_hz=60,
                                       units=50, load_pu=load, running=True)
        cases["single-phase motors", f"load of {load:g}"] = air, [f"D.{phase}" for phase in PHASES]
    dt = 1 / 60 / steps
    for (name, kind), (net, currents) in cases.items():
        run = qt.simulate(net, dt, cycles / 60, start="steady")
        amps = np.abs([run.i(current)[1:] for current in currents])
        peaks = amps.reshape(len(currents), cycles, steps).max(axis=2).T
        yield dict(case=f"{name}, {kind}", reference="last cycle", quantity="phase current", unit="A", dt_s=dt,
                   max_error=np.abs(peaks - peaks[-1]).max(), peak=peaks[-1].max())


def study():
    """All rows. Raise an error if a result does not approach its reference."""
    flows, faults = list(flow_rows()), list(fault_rows())
    for row in flows:
        # What remains with a small step: generators share their reactive power through a droop of 1e-7
        if row["dt_s"] == min(STEPS) and row["max_error"] > {"voltage": 1e-6, "angle": 1e-4}[row["quantity"]]:
            raise ArithmeticError(f"{row['case']}: the {row['quantity']} is wrong by {row['max_error']:.3g} "
                                  f"{row['unit']}")
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in faults):
        first, *_, last = (r for r in faults if (r["case"], r["quantity"]) == key)
        # Second order would divide the error by the square of this ratio.
        if last["max_error"] > first["max_error"] / (first["dt_s"] / last["dt_s"]) ** 1.5:
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    return [*flows, *faults, *still_rows()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = study()
    with (args.out / "power_flow_start.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(f"{r['case']:38s} {r['reference']:22s} {r['quantity']:16s} dt {r['dt_s'] * 1e6:3g} us  "
              f"{r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    print(f"Saved {args.out / 'power_flow_start.csv'}")


if __name__ == "__main__":
    main()
