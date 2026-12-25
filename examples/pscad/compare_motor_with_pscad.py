#!/usr/bin/env python3
"""Compare qtransient's induction motor with those of PSCAD, and both with the exact solution.

Run from the repository root after run_motor_benchmark.py has written
examples/pscad/results/pscad_mo_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_motor_with_pscad.py

It simulates both cases with the four time steps of the PSCAD runs, prints the
largest errors and writes pscad_motor_summary.csv next to this script, or into
--out DIR. The exact solution is that of examples/validate_motor.py.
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

import validate_motor as reference  # noqa: E402
from compare_grid_following_with_pscad import save  # noqa: E402
from run_grid_following_benchmark import STEPS_US  # noqa: E402
from run_motor_benchmark import CASES, FALL, HZ, RISE, SIGNALS  # noqa: E402 - what PSCAD used
from validate_grid_following import straight  # noqa: E402

RESULTS = HERE / "results"
POLES = 4  # PSCAD gives speed and torque in per unit, so its cases do not depend on this number
FIELDS = ("case", "step_us", "quantity", "unit", "pscad_error", "qtransient_error", "peak")


def load_pscad(name: str) -> dict:
    """Read a CSV written by run_motor_benchmark.py into {step in us: {column: array}}."""
    with open(RESULTS / f"pscad_mo_{name}.csv", newline="", encoding="utf-8") as fh:
        header, *rows = csv.reader(fh)
    if tuple(header) != ("STEP_US", "TIME", *SIGNALS):
        raise ValueError(f"unexpected columns {header}")
    data = np.array(rows, dtype=float)
    return {dt: dict(zip(header[1:], data[data[:, 0] == dt, 1:].T)) for dt in STEPS_US}


def build(data: dict) -> reference.Plant:
    """The case of run_motor_benchmark.py for the exact solution and for the package."""
    if not math.isclose(2 * math.pi * HZ, reference.W):
        raise ValueError("the exact solution is made for another frequency")
    (start, full), (a, b, c, d), depth = RISE, FALL, data["depth"]
    rise = (0, 0), (start, 0), (full, 1)
    sag = straight(*rise, (a, 1), (b, depth), (c, depth), (d, 1))
    return reference.Plant(
        va=data["va"], volts=data["volts"], poles=POLES, stator=data["stator"], core=data["core"], rotor=data["rotor"],
        second=data["second"], h=data["h"], end=data["end"], speed=data["speed"], until=data["until"],
        size=[sag if phase in data["phases"] else straight(*rise) for phase in "ABC"],
        load=[(0.0, lambda speed: data["load"] * speed ** 2)], grid_va=1e6 * data["mva"], x_over_r=data["x_over_r"])


def pscad_values(ps: dict, case: reference.Plant) -> dict:
    """Like Plant.solve, in A, V, N m and rpm. The currents add up to zero."""
    a, b = -1e3 * ps["I_MA"], -1e3 * ps["I_MB"]
    return {"amps": np.array([a, b, -a - b]), "volts": 1e3 * np.array([ps[f"V_T{phase}"] for phase in "ABC"]),
            "speed": ps["W_M"] * 120 * HZ / POLES, "torque": ps["T_E"] * case.va * POLES / 2 / reference.W}


def compare(name: str, data: dict) -> list:
    """One row per time step and quantity, with the largest values over all samples."""
    case, spacing = build(data), data["spacing_us"] * 1e-6
    times = spacing * np.arange(1, round(data["end"] / spacing) + 1)
    exact, rows = case.solve(times), []
    for dt, ps in load_pscad(name).items():
        ps = {key: values[np.rint(times / ps["TIME"][1]).astype(int)] for key, values in ps.items()}
        both = pscad_values(ps, case), reference.found(case.run(dt * 1e-6), times)
        for key, (what, unit) in reference.QUANTITIES.items():
            errors = (float(np.abs(ours[key] - exact[key]).max()) for ours in both)
            rows.append((name, f"{dt:g}", what, unit, *errors, float(np.abs(exact[key]).max())))
    return rows


def main(out: Path = HERE) -> list:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, data in CASES:
        found = compare(name, data)
        for _, dt, what, unit, pscad, ours, peak in found:
            print(f"{name:6s} {dt:>3s} us  {what:14s} error of PSCAD {pscad:8.2g}, of qtransient {ours:8.2g} "
                  f"of {peak:.4g} {unit}")
        rows += found
    save(out / "pscad_motor_summary.csv", FIELDS,
         [[*row[:4], *(f"{value:.3e}" for value in row[4:6]), f"{row[6]:.6g}"] for row in rows])
    print(f"Saved {out / 'pscad_motor_summary.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
