#!/usr/bin/env python3
"""Compare qtransient's inverter with one drawn in PSCAD, and both with the exact solution.

Run from the repository root after run_grid_following_benchmark.py has written
examples/pscad/results/pscad_gf_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_grid_following_with_pscad.py

It simulates the three cases with the four time steps of the PSCAD runs and
prints the largest errors of the phase currents, the voltages and the frequency
of the phase-locked loop. For the weak grid it also finds how fast the
oscillation grows or decays, and what this rate tends to at a step of zero. It
writes pscad_grid_following_summary.csv and pscad_grid_following_stability.csv
next to this script, or into --out DIR. The exact solution and the eigenvalues
are those of examples/validate_grid_following.py.
In PSCAD the controls run from t = 0. The inverter of qtransient starts when it
sees a voltage. Each program is compared with the exact solution for its own start.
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

import validate_grid_following as reference  # noqa: E402
from run_grid_following_benchmark import (CASES, FALL, HZ, INVERTER, RISE, SIGNALS, SPACING_US,  # noqa: E402
                                          STEPS_US)  # what PSCAD used
from validate_grid_following import TURN, straight  # noqa: E402

import qtransient as qt  # noqa: E402

RESULTS = HERE / "results"
FIELDS = ("case", "step_us", "quantity", "unit", "pscad_error", "qtransient_error", "peak")
SOURCES = ("eigenvalue", "exact", "pscad", "qtransient")
GROWTH = ("step_us", *("growth_" + source for source in SOURCES), *("hz_" + source for source in SOURCES))
LATE = 160e-3  # s, from here on the oscillation on the weak grid is alone
UNITS = {"phase current": "A", "voltage": "V", "frequency of the loop": "Hz"}


def load_pscad(name: str) -> dict:
    """Read a CSV written by run_grid_following_benchmark.py into {step in us: {column: array}}."""
    with open(RESULTS / f"pscad_gf_{name}.csv", newline="", encoding="utf-8") as fh:
        header, *rows = csv.reader(fh)
    if tuple(header) != ("STEP_US", "TIME", *SIGNALS):
        raise ValueError(f"unexpected columns {header}")
    data = np.array(rows, dtype=float)
    return {dt: dict(zip(header[1:], data[data[:, 0] == dt, 1:].T)) for dt in STEPS_US}


def build(data: dict) -> reference.Case:
    """The case of run_grid_following_benchmark.py for the exact solution and for the package."""
    if not math.isclose(2 * math.pi * HZ, reference.W):
        raise ValueError("the exact solution is made for another frequency")
    ramp = lambda level, start, end: straight((0, 0), (start, 0), (end, level))
    rise, a, b, c, d = (0, 0), *FALL
    sag = straight(rise, (RISE, 1), (a, 1), (b, data["depth"]), (c, data["depth"]), (d, 1))
    shift = data["shift_deg"]
    return reference.Case(
        end=data["end"], size=[sag if phase in data["phases"] else straight(rise, (RISE, 1)) for phase in "ABC"],
        p=ramp(*data["p"]), q=ramp(*data["q"]), angle=straight(rise, (a, 0), (b, shift), (c, shift), (d, 0)),
        scr=data["scr"], x_over_r=data["x_over_r"], rated_va=INVERTER["va"], rated_v=INVERTER["line_v"],
        x=INVERTER["x"], r=INVERTER["r"], b=INVERTER["b"], damping=INVERTER["damping"],
        current_s=INVERTER["current_s"], pll_hz=data["pll_hz"], filter_s=INVERTER["filter_s"],
        limit=INVERTER["limit"])


def pscad_values(ps: dict) -> dict:
    """Like validate_grid_following.reported, in A, V and Hz. The currents add up to zero."""
    a, b = -1e3 * ps["I_GA"], -1e3 * ps["I_GB"]
    v = 2e3 / 3 * (ps["V_TA"] + ps["V_TB"] * TURN + ps["V_TC"] / TURN)
    return {"phase current": np.array([a, b, -a - b]), "voltage": v, "frequency of the loop": ps["W"] / (2 * math.pi)}


def named(found: dict) -> dict:
    return dict(zip(UNITS, (found["currents"], found["volts"], found["hz"])))


def compare(name: str, data: dict) -> tuple:
    """One row per time step and quantity, with the largest values over all samples.

    The weak grid gives a second list of rows, with the growth rate of its oscillation.
    """
    case, step = build(data), SPACING_US * 1e-6
    times = step * np.arange(1, round(data["end"] / step) + 1)
    exact = [named(case.solve(times, waits=waits)) for waits in (False, True)]
    modes = case.eigenvalues(data["p"][0], data["q"][0])[1]
    mode, late = max(modes[modes.imag > 300], key=lambda s: s.real), times > LATE
    rows, growth = [], []
    for dt, ps in load_pscad(name).items():
        ps = {key: values[np.rint(times / ps["TIME"][1]).astype(int)] for key, values in ps.items()}
        run = qt.simulate(case.circuit(), dt * 1e-6, data["end"])
        found = pscad_values(ps), named(reference.reported(run, times))
        for what, unit in UNITS.items():
            errors = (float(np.abs(ours[what] - best[what]).max()) for ours, best in zip(found, exact))
            rows.append((name, f"{dt:g}", what, unit, *errors, float(np.abs(exact[0][what]).max())))
        if name == "weak_grid":
            swings = [reference.oscillation(times[late], values["frequency of the loop"][late], mode)
                      for values in (exact[0], *found)]
            growth.append((f"{dt:g}", *(s.real for s in (mode, *swings)),
                           *(s.imag / (2 * math.pi) for s in (mode, *swings))))
    return rows, growth


def without_step(growth: list) -> tuple:
    """The row for a time step of zero, from parabolas through the values at 5, 10 and 20 us."""
    at = {row[0]: np.array(row[1:]) for row in growth}
    return ("0", *((8 * at["5"] - 6 * at["10"] + at["20"]) / 3))


def save(path: Path, fields: tuple, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def main(out: Path = HERE) -> tuple:
    out.mkdir(parents=True, exist_ok=True)
    rows, growth = [], []
    for name, data in CASES:
        found, more = compare(name, data)
        for _, dt, what, unit, pscad, ours, peak in found:
            print(f"{name:10s} {dt:>3s} us  {what:22s} error of PSCAD {pscad:8.2g}, of qtransient {ours:8.2g} "
                  f"of {peak:.4g} {unit}")
        more += [without_step(more)] if more else []
        for dt, *values in more:
            rates = (f"{source} {rate:.1f} 1/s at {hz:.0f} Hz" for source, rate, hz in zip(SOURCES, values, values[4:]))
            print(f"{name:10s} {dt:>3s} us  growth of the oscillation: {', '.join(rates)}")
        rows, growth = rows + found, growth + more
    save(out / "pscad_grid_following_summary.csv", FIELDS,
         [[*row[:4], *(f"{value:.3e}" for value in row[4:6]), f"{row[6]:.6g}"] for row in rows])
    save(out / "pscad_grid_following_stability.csv", GROWTH,
         [[row[0], *(f"{value:.4g}" for value in row[1:])] for row in growth])
    print(f"Saved both summaries in {out}")
    return rows, growth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
