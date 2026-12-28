#!/usr/bin/env python3
"""Compare qtransient's grid-forming inverter with one drawn in PSCAD, and both with the exact solution.

Run from the repository root after run_grid_forming_benchmark.py has written
examples/pscad/results/pscad_gm_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_grid_forming_with_pscad.py

It simulates the three cases with the four time steps of the PSCAD runs and
prints the largest errors of the phase currents, the voltages and the frequency.
In the sag PSCAD is furthest off, because its control blocks act one step late.
There the script also runs the package with a copy of the controls that acts just
as late. For the fast power measurement it finds how fast the oscillation grows,
and what this rate tends to at a step of zero. It writes pscad_grid_forming_summary.csv,
pscad_grid_forming_delay.csv and pscad_grid_forming_stability.csv next to this script,
or into --out DIR. The exact solution and the eigenvalues are those of
examples/validate_grid_forming.py.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import validate_grid_forming as reference  # noqa: E402
from compare_grid_following_with_pscad import FIELDS, GROWTH, SOURCES, save, without_step  # noqa: E402
from run_grid_following_benchmark import INVERTER as BRIDGE, SIGNALS, SPACING_US, STEPS_US  # noqa: E402
from run_grid_forming_benchmark import CASES, INVERTER  # noqa: E402 - what PSCAD used
from validate_grid_following import oscillation, straight  # noqa: E402

import qtransient as qt  # noqa: E402

RESULTS = HERE / "results"
LATE = 160e-3  # s, from here on the oscillation on the strong grid is alone
UNITS = {"phase current": "A", "voltage": "V", "frequency": "Hz"}
DELAY = "step_us", "pscad_error_a", "late_copy_error_a", "between_them_a"


def load_pscad(name: str, steps=STEPS_US) -> dict:
    """Read a CSV written by run_grid_forming_benchmark.py into {step in us: {column: array}}."""
    with open(RESULTS / f"pscad_gm_{name}.csv", newline="", encoding="utf-8") as fh:
        header, *rows = csv.reader(fh)
    if tuple(header) != ("STEP_US", "TIME", *SIGNALS):
        raise ValueError(f"unexpected columns {header}")
    data = np.array(rows, dtype=float)
    return {dt: dict(zip(header[1:], data[data[:, 0] == dt, 1:].T)) for dt in steps}


def build(data: dict, steady: bool = False) -> reference.Case:
    """The case of run_grid_forming_benchmark.py for the exact solution and for the package.

    With ``steady`` the voltage of the grid and the power do not change.
    """
    (level, start, end), (a, b, c, d), depth, shift = data["power"], data["fall"], data["depth"], data["shift_deg"]
    size = straight((0, 0), (data["rise"], 1), (a, 1), (b, depth), (c, depth), (d, 1))
    angle = straight((0, 90), (a, 90), (b, 90 + shift), (c, 90 + shift), (d, 90))  # phase a is a cosine
    power = straight((0, 0), (start, 0), (end, level))
    if steady:
        size, angle, power = (straight((0, value)) for value in (1, 90, level))
    return reference.Case(
        end=data["end"], branch=reference.impedance(data["scr"], data["x_over_r"]), size=(size,) * 3, angle=angle,
        p=power, p_droop=data["droop"], q_droop=INVERTER["q_droop"], loop_s=INVERTER["loop_s"], limit=INVERTER["limit"],
        filters=(data["p_filter_s"], INVERTER["q_filter_s"], INVERTER["voltage_filter_s"]), rated_va=BRIDGE["va"],
        rated_v=BRIDGE["line_v"], x=BRIDGE["x"], r=BRIDGE["r"], b=BRIDGE["b"], damping=BRIDGE["damping"],
        current_s=BRIDGE["current_s"], start_s=0.0, rise_s=data["rise"], angle_deg=90.0)


def pscad_values(ps: dict) -> dict:
    """Like validate_grid_forming.reported, in A, V and Hz. The currents add up to zero."""
    a, b = -1e3 * ps["I_GA"], -1e3 * ps["I_GB"]
    v = 1e3 * np.array([ps["V_TA"], ps["V_TB"], ps["V_TC"]])
    return {"phase current": np.array([a, b, -a - b]), "voltage": v - v.mean(axis=0),
            "frequency": ps["W"] / (2 * math.pi)}


def named(found: dict) -> dict:
    return dict(zip(UNITS, (found["currents"], found["volts"], found["hz"])))


def one_step_late(case: reference.Case, dt: float) -> qt.SimulationResult:
    """The same circuit with the equations of the reference as a control function of the package.

    Like PSCAD's blocks they read the voltages and currents of the step before. The frame in
    which they look at them has already turned to its new angle.
    """
    net = qt.Circuit("controls one step late")
    for k, x in enumerate("abc"):
        net.add_voltage_source("V" + x, "s" + x, "0", lambda t, k=k: case.grid(t)[k], r_series=case.branch_r)
        net.add_inductor("L" + x, x, "s" + x, case.branch_l)
        net.add_voltage_source("E" + x, "e" + x, "0", 0, r_series=case.r)
        net.add_inductor("F" + x, "e" + x, x, case.l)
        net.add_resistor("D" + x, x, "d" + x, case.damping)
        net.add_capacitor("C" + x, "d" + x, "0", case.c)
    y = [0.0] * 9 + [case.first] + [0.0] * 5  # the states of reference.Case.slopes

    def control(now):
        t = now.t + dt  # when the sources reach the voltages of this call
        y[:9] = [now.i("F" + x) for x in "abc"] + [now.v("d" + x) for x in "abc"] + [now.i("L" + x) for x in "abc"]
        y[9] += dt * reference.W * case.p_droop * (case.p(t) - y[10] / case.va)
        angle = reference.W * t + y[9]
        _, along, across, *_ = case.bridge(y, t, case.terminals(y, t), angle)
        rates = case.slopes(y, t, "works" if t > case.rise_s + dt / 2 else "rises")
        y[10:] = [value + dt * rate for value, rate in zip(y[10:], rates[10:])]
        for x, volts in zip("abc", reference.phases(along, across, angle)):
            now.source("E" + x, volts)

    return qt.simulate(net, dt, case.end, control=control)


def compare(name: str, data: dict, steps=STEPS_US) -> tuple:
    """One row per time step and quantity, with the largest errors over all samples.

    The sag gives a second list of rows, for a copy of the controls that acts one step late, and
    the strong grid a third one, with the growth rate of its oscillation.
    """
    case, step = build(data), SPACING_US * 1e-6
    times = step * np.arange(1, round(data["end"] / step) + 1)
    exact, late = named(case.solve(times)), times > LATE
    if name == "fast_filter":
        modes = build(data, steady=True).eigenvalues(data["power"][0])
        mode = max(modes[modes.imag > 200], key=lambda s: s.real)
    rows, delay, growth = [], [], []
    for dt, ps in load_pscad(name, steps).items():
        ps = {key: values[np.rint(times / ps["TIME"][1]).astype(int)] for key, values in ps.items()}
        run = qt.simulate(case.circuit(), dt * 1e-6, data["end"])
        found = pscad_values(ps), named(reference.reported(run, times))
        for what, unit in UNITS.items():
            errors = (float(np.abs(ours[what] - exact[what]).max()) for ours in found)
            rows.append((name, f"{dt:g}", what, unit, *errors, float(np.abs(exact[what]).max())))
        if name == "sag":
            copy, k = one_step_late(case, dt * 1e-6), np.rint(times / (dt * 1e-6)).astype(int)
            best, pscad = (values["phase current"] for values in (exact, found[0]))
            copy = np.array([copy.i("L" + x)[k] for x in "abc"])
            delay.append((f"{dt:g}", *(float(np.abs(a - b).max()) for a, b in (
                (pscad, best), (copy, best), (pscad, copy)))))
        if name == "fast_filter":
            swings = [oscillation(times[late], values["frequency"][late], mode) for values in (exact, *found)]
            growth.append((f"{dt:g}", *(s.real for s in (mode, *swings)),
                           *(s.imag / (2 * math.pi) for s in (mode, *swings))))
    return rows, delay, growth


def main(out: Path = HERE) -> tuple:
    out.mkdir(parents=True, exist_ok=True)
    rows, delay, growth = [], [], []
    for name, data in CASES:
        found, copies, more = compare(name, data)
        for _, dt, what, unit, pscad, ours, peak in found:
            print(f"{name:12s} {dt:>3s} us  {what:14s} error of PSCAD {pscad:8.2g}, of qtransient {ours:8.2g} "
                  f"of {peak:.4g} {unit}")
        for dt, _, error, apart in copies:
            print(f"{name:12s} {dt:>3s} us  phase current  error of the copy that acts one step late {error:.3g} A, "
                  f"at most {apart:.2g} A from PSCAD")
        more += [without_step(more)] if more else []
        for dt, *values in more:
            rates = (f"{source} {rate:.1f} 1/s at {hz:.0f} Hz" for source, rate, hz in zip(SOURCES, values, values[4:]))
            print(f"{name:12s} {dt:>3s} us  growth of the oscillation: {', '.join(rates)}")
        rows, delay, growth = rows + found, delay + copies, growth + more
    save(out / "pscad_grid_forming_summary.csv", FIELDS,
         [[*row[:4], *(f"{value:.3e}" for value in row[4:6]), f"{row[6]:.6g}"] for row in rows])
    save(out / "pscad_grid_forming_delay.csv", DELAY, [[row[0], *(f"{v:.4g}" for v in row[1:])] for row in delay])
    save(out / "pscad_grid_forming_stability.csv", GROWTH,
         [[row[0], *(f"{value:.4g}" for value in row[1:])] for row in growth])
    print(f"Saved three summaries in {out}")
    return rows, delay, growth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
