#!/usr/bin/env python3
"""Compare qtransient's battery and storage plant with those in PSCAD, and both with the exact solution.

Run from the repository root after run_battery_benchmark.py has written
examples/pscad/results/pscad_bt_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_battery_with_pscad.py

It simulates both cases with the four time steps of the PSCAD runs, prints the
largest errors and writes pscad_battery_summary.csv next to this script, or into
--out DIR. The exact solution of the plant is that of examples/validate_battery.py.
For the battery alone it is a short system of differential equations.
The voltage of PSCAD's battery is there from t = 0. So the capacitor of the
plant draws a large current first, and the comparison begins after 40 ms.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import compare_grid_following_with_pscad as inverter  # noqa: E402
import validate_battery as reference  # noqa: E402
from run_battery_benchmark import BATTERY, CASES, SIGNALS, TABLE  # noqa: E402 - what PSCAD used
from run_grid_following_benchmark import FALL, HZ, INVERTER, RISE, SPACING_US, STEPS_US  # noqa: E402
from validate_grid_following import straight  # noqa: E402

import qtransient as qt  # noqa: E402

RESULTS = HERE / "results"
FIELDS = ("case", "step_us", "quantity", "unit", "pscad_error", "qtransient_error", "peak")
AFTER = 40e-3  # s
VOLTS = [(soc / 100, volts) for soc, volts in reversed(TABLE)]  # as add_battery takes them
UNITS = {"phase current": "A", "voltage": "V", "frequency of the loop": "Hz", "battery current": "A",
         "DC voltage": "V", "state of charge": "%"}


def load_pscad(name: str) -> dict:
    """Read a CSV written by run_battery_benchmark.py into {step in us: {column: array}}."""
    with open(RESULTS / f"pscad_bt_{name}.csv", newline="", encoding="utf-8") as fh:
        header, *rows = csv.reader(fh)
    if tuple(header) != ("STEP_US", "TIME", *SIGNALS[name]):
        raise ValueError(f"unexpected columns {header}")
    data = np.array(rows, dtype=float)
    return {dt: dict(zip(header[1:], data[data[:, 0] == dt, 1:].T)) for dt in STEPS_US}


def dc_values(ps: dict) -> dict:
    return {"battery current": 1e3 * ps["I_BT"], "DC voltage": 1e3 * ps["V_DC"], "state of charge": ps["SOC"]}


# ------------------------------------------------------------ the battery alone
def load(pulses: list):
    """Current of the source in A as a function of time."""
    ramps = [straight((0, 0), (start, 0), (end, 1e3 * level)) for level, start, end in pulses]
    return lambda t: sum(ramp(t) for ramp in ramps)


def discharge(data: dict, times):
    """Exact solution: the charge that has left and the voltage of the RC pair follow from the current."""
    amps, (ohm, farad) = load(data["pulses"]), BATTERY["rc"]
    ends = [0.0, *(t for pulse in data["pulses"] for t in pulse[1:]), data["end"]]
    y, out = np.zeros(2), np.zeros((len(times), 2))
    for start, end in zip(ends, ends[1:]):
        s = solve_ivp(lambda t, y: (amps(t) / (3600 * data["ah"]), (amps(t) - y[1] / ohm) / farad), (start, end), y,
                      method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)
        now = (times > start) & (times <= end + 1e-12)
        out[now], y = s.sol(times[now]).T, s.y[:, -1]
    i, soc = np.array([amps(t) for t in times]), data["soc"] / 100 - out[:, 0]
    volts = np.interp(soc, *np.array(VOLTS).T) - BATTERY["r_ohm"] * i - out[:, 1]
    return {"battery current": i, "DC voltage": volts, "state of charge": 100 * soc}


def battery_alone(data: dict):
    net = qt.Circuit("battery")
    net.add_battery("B", "p", "0", open_circuit_v=VOLTS, capacity_ah=data["ah"], soc=data["soc"] / 100,
                    r_ohm=BATTERY["r_ohm"], rc=[BATTERY["rc"]], rise_s=0.0)
    return net.add_current_source("I", "p", "0", load(data["pulses"]))


# ------------------------------------------------------------------- the plant
def build(data: dict) -> reference.Storage:
    """The case of run_battery_benchmark.py for the exact solution and for the package."""
    if not math.isclose(2 * math.pi * HZ, reference.W):
        raise ValueError("the exact solution is made for another frequency")
    ramp = lambda level, start, end: straight((0, 0), (start, 0), (end, level))
    rise, (a, b, c, d), depth = ((0, 0), (RISE, 1)), FALL, data["depth"]
    size = [straight(*rise, (a, 1), (b, depth), (c, depth), (d, 1)) if phase in data["phases"] else straight(*rise)
            for phase in "ABC"]
    return reference.Storage(
        ah=data["ah"], soc=data["soc"] / 100, volts=VOLTS, **BATTERY, rise_s=0.0, end=data["end"], size=size,
        p=ramp(*data["p"]), q=ramp(*data["q"]), scr=data["scr"], x_over_r=data["x_over_r"], rated_va=INVERTER["va"],
        rated_v=INVERTER["line_v"], x=INVERTER["x"], r=INVERTER["r"], b=INVERTER["b"], damping=INVERTER["damping"],
        current_s=INVERTER["current_s"], pll_hz=data["pll_hz"], filter_s=INVERTER["filter_s"], limit=INVERTER["limit"])


def named(found: dict) -> dict:
    return dict(zip(UNITS, (found["currents"], found["volts"], found["hz"], found["battery"], found["dc"],
                            100 * found["soc"])))


def compare(name: str, data: dict) -> list:
    """One row per time step and quantity, with the largest values over all samples after the start."""
    spacing = data.get("spacing_us", SPACING_US) * 1e-6
    times = spacing * np.arange(1, round(data["end"] / spacing) + 1)
    if name == "discharge":
        exact = [discharge(data, times)] * 2
    else:
        case = build(data)
        # In PSCAD the controls run from t = 0. The inverter of qtransient waits until it sees a voltage.
        exact = [named(case.solve(times, waits=waits)) for waits in (False, True)]
    rows, late = [], times > AFTER
    for dt, ps in load_pscad(name).items():
        ps = {key: values[np.rint(times / ps["TIME"][1]).astype(int)] for key, values in ps.items()}
        if name == "discharge":
            run = qt.simulate(battery_alone(data), dt * 1e-6, data["end"])
            k = np.rint(times / run.t[1]).astype(int)
            found = dc_values(ps), dict(zip(exact[0], (run.i("B")[k], run.v("p")[k], 100 * run.signals["B.soc"][k])))
        else:
            run = qt.simulate(case.circuit(), dt * 1e-6, data["end"])
            found = {**inverter.pscad_values(ps), **dc_values(ps)}, named(reference.found(run, times))
        for what in exact[0]:
            errors = (float(np.abs(ours[what] - best[what])[..., late].max()) for ours, best in zip(found, exact))
            rows.append((name, f"{dt:g}", what, UNITS[what], *errors, float(np.abs(exact[0][what][..., late]).max())))
    return rows


def main(out: Path = HERE) -> list:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, data in CASES:
        found = compare(name, data)
        for _, dt, what, unit, pscad, ours, peak in found:
            print(f"{name:10s} {dt:>3s} us  {what:22s} error of PSCAD {pscad:8.2g}, of qtransient {ours:8.2g} "
                  f"of {peak:.4g} {unit}")
        rows += found
    inverter.save(out / "pscad_battery_summary.csv", FIELDS,
                  [[*row[:4], *(f"{value:.3e}" for value in row[4:6]), f"{row[6]:.6g}"] for row in rows])
    print(f"Saved {out / 'pscad_battery_summary.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
