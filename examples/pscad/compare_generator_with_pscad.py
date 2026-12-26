#!/usr/bin/env python3
"""Compare qtransient's synchronous generator with PSCAD's machine, and both with the exact solution.

Run from the repository root after run_generator_benchmark.py has written
examples/pscad/results/pscad_sg_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_generator_with_pscad.py

It simulates the three cases with the four time steps of the PSCAD runs, prints the
largest errors after the start and writes pscad_generator_summary.csv next to this
script, or into --out DIR. With --steps 50 20 it leaves out the two finest steps, which
take most of the time. The exact solution is that of examples/validate_generator.py.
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

import qtransient as qt  # noqa: E402
import validate_generator as reference  # noqa: E402
from compare_grid_following_with_pscad import save  # noqa: E402
from run_generator_benchmark import CASES, FREE, HZ, SIGNALS  # noqa: E402 - what PSCAD used
from run_grid_following_benchmark import STEPS_US  # noqa: E402
from validate_grid_following import straight  # noqa: E402

RESULTS = HERE / "results"
FIELDS = ("case", "step_us", "quantity", "unit", "pscad_error", "qtransient_error", "peak")


def load_pscad(name: str, steps=STEPS_US) -> dict:
    """Read a CSV written by run_generator_benchmark.py into {step in us: {column: array}}."""
    with open(RESULTS / f"pscad_sg_{name}.csv", newline="", encoding="utf-8") as fh:
        header, *rows = csv.reader(fh)
    if tuple(header) != ("STEP_US", "TIME", *SIGNALS):
        raise ValueError(f"unexpected columns {header}")
    data = np.array(rows, dtype=float)
    return {dt: dict(zip(header[1:], data[data[:, 0] == dt, 1:].T)) for dt in steps}


def build(data: dict) -> reference.Plant:
    """The case of run_generator_benchmark.py for the exact solution and for the package."""
    if not math.isclose(2 * math.pi * HZ, reference.W):
        raise ValueError("the exact solution is made for another frequency")
    level, start, end = data["power"]
    full, event = straight((0, 1), (1, 1)), straight((0, 1), *data["size"])
    branch = reference.Branch(data["r"], data["x"], sizes=[event if p in data["phases"] else full for p in "ABC"])
    return reference.Plant(
        data["machine"], [branch], end=data["end"], power=straight((0, 0), (start, 0), (end, level)),
        exciter=qt.SEXS(**data["exciter"]) if "exciter" in data else None,
        governor=qt.TGOV1(**data["governor"]) if "governor" in data else None)


def pscad_values(ps: dict, case: reference.Plant) -> dict:
    """Like Plant.solve, in A, V, N m, rpm and W. The currents add up to zero."""
    a, b = 1e3 * ps["I_GA"], 1e3 * ps["I_GB"]
    return {"amps": np.array([a, b, -a - b]), "volts": 1e3 * np.array([ps[f"V_T{phase}"] for phase in "ABC"]),
            "speed": ps["W_G"] * 120 * HZ / case.data["poles"], "torque": ps["T_E"] * case.nm, "efd": ps["E_F"],
            "power": ps["P_M"] * case.data["rated_va"]}


def compare(name: str, data: dict, steps=STEPS_US) -> list:
    """One row per time step and quantity, with the largest values over all samples after the start."""
    case, spacing = build(data), data["spacing_us"] * 1e-6
    times = spacing * np.arange(1, round(data["end"] / spacing) + 1)
    exact, rows, late = case.solve(times), [], times > FREE + 1e-9
    for dt, ps in load_pscad(name, steps).items():
        ps = {key: values[np.rint(times / ps["TIME"][1]).astype(int)] for key, values in ps.items()}
        both = pscad_values(ps, case), reference.found(case.run(dt * 1e-6), times)
        for key, (what, unit) in reference.shown(case).items():
            errors = (float(np.abs(ours[key] - exact[key])[..., late].max()) for ours in both)
            rows.append((name, f"{dt:g}", what, unit, *errors, float(np.abs(exact[key]).max())))
    return rows


def main(out: Path = HERE, steps=STEPS_US) -> list:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, data in CASES:
        found = compare(name, data, steps)
        for _, dt, what, unit, pscad, ours, peak in found:
            print(f"{name:10s} {dt:>3s} us  {what:14s} error of PSCAD {pscad:8.2g}, of qtransient {ours:8.2g} "
                  f"of {peak:.4g} {unit}")
        rows += found
    save(out / "pscad_generator_summary.csv", FIELDS,
         [[*row[:4], *(f"{value:.3e}" for value in row[4:6]), f"{row[6]:.6g}"] for row in rows])
    print(f"Saved {out / 'pscad_generator_summary.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    parser.add_argument("--steps", type=float, nargs="+", choices=STEPS_US, default=STEPS_US, help="time steps in us")
    args = parser.parse_args()
    main(args.out, args.steps)
