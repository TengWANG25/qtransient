"""Compare the QSVT solver of NWQLib with HHL on the same line and the same power flow.

Run python examples/qsvt_study.py --out benchmark-run from the checkout. It needs
Python 3.12 or later, the extra nwqlib and PYPOWER, and takes about a minute.
Every solver has to reach the same accuracy. The study counts how often the circuits
use the gate that holds the matrix until every solve has succeeded once. Reading out
the solution is not counted. docs/qsvt.md explains the results.
"""
from __future__ import annotations

import argparse
import csv
import warnings
from math import ceil
from pathlib import Path

import numpy as np

import qtransient as qt
from line_energization import build_circuit
from qtransient import powerflow as pf

LINE_TARGET = 1e-3  # V
MISMATCH = 1e-8  # per unit
SOLVERS = (
    ("HHL", qt.HHLSolver, range(2, 9)),
    ("signed HHL", qt.SignedHHLSolver, range(3, 10)),
    ("QSVT", qt.QSVTSolver, (0.9, 0.7, 0.5, 0.3, 0.1, 0.03, 0.01, 0.001)),
)
FIELDS = ("case", "scaled", "kappa", "solver", "setting", "met", "largest_error", "unit", "iterations", "qubits",
          "uses_per_run", "cx_per_run", "solves", "expected_runs", "uses_in_all")


def uses(solver, info) -> int:
    """How often one circuit uses the gate that holds the matrix. For HHL this is a lower bound.

    Phase estimation and its inverse evolve under the matrix for ``2 (2^m - 1) t0`` in
    units of 1 / norm. Half of it is enough for a circuit that switches between forwards
    and backwards. An evolution for the time t takes about t uses or more.
    """
    if "matrix_uses" in info:
        return info["matrix_uses"]
    return ceil((2 ** solver.clock_qubits - 1) * solver.evolution_time)


def cost(parts) -> dict:
    """Add up the matrices of one case. ``parts`` holds a solver and its statistics for each of them."""
    each = [(uses(solver, info), info["expected_postselection_attempts"]) for solver, info in parts]
    return dict(kappa=max(solver.info()["kappa"] for solver, _ in parts),
                qubits=max(info["total_qubits"] for _, info in parts), uses_per_run=max(n for n, _ in each),
                solves=sum(info["quantum_calls"] for _, info in parts), expected_runs=round(sum(r for _, r in each)),
                uses_in_all=round(sum(n * r for n, r in each)))


def line(make, scaled) -> dict:
    """The two-section line of line_energization.py over 20 ms, with at most 1 mV of error from the solver."""
    solver = make()
    goal = qt.VoltageTolerance("n4", LINE_TARGET, max_refinements=30)
    run = qt.simulate(build_circuit(), 10e-6, 20e-3, qt.DiagonalScaling(solver) if scaled else solver, accuracy=goal)
    error = run.max_error(qt.simulate(build_circuit(), 10e-6, 20e-3), ["n4"])
    # Each evolution of HHL is built from the whole matrix here, whatever its duration. Larger matrices do not allow that.
    return dict(met=run.accuracy.met, largest_error=error, unit="V", cx_per_run=solver.resource_counts()["cx"],
                **cost([(solver, run.solver)]))


def power_flow(make, scaled) -> dict:
    """The IEEE 14-bus case by the fast decoupled method, which solves with two matrices."""
    from pypower import api as pp

    case = pf.from_ppc(pp.case14(), "case14")
    pair = make(), make()
    run = pf.ac_power_flow(case, *(map(qt.DiagonalScaling, pair) if scaled else pair), tol=MISMATCH)
    error = float(np.abs(run.vm - pf.ac_power_flow(case, tol=1e-12).vm).max())
    return dict(met=run.converged, largest_error=error, unit="pu", iterations=run.iterations,
                **cost(list(zip(pair, (run.solver["P"], run.solver["Q"])))))


CASES = {"line": line, "14-bus power flow": power_flow}


def study(cases=CASES, solvers=SOLVERS) -> list:
    return [dict(case=case, scaled=scaled, solver=name, setting=setting, **cases[case](lambda: kind(setting), scaled))
            for case in cases for scaled in (False, True) for name, kind, settings in solvers for setting in settings]


def best(rows) -> list:
    """For each case, the HHL run of either kind and the QSVT run that met the target with the fewest uses."""
    groups = {}
    for row in rows:
        if row["met"]:
            groups.setdefault((row["case"], row["scaled"], row["solver"] == "QSVT"), []).append(row)
    return [min(group, key=lambda row: row["uses_in_all"]) for group in groups.values()]


def main(out: Path) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a small clock does not resolve the smallest eigenvalue
        rows = study()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "qsvt.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({**row, "kappa": f"{row['kappa']:.2f}", "largest_error": f"{row['largest_error']:.2e}"}
                         for row in rows)
    for row in best(rows):
        print(f"{row['case'] + (', scaled' if row['scaled'] else ''):26s} {row['solver']:10s} {row['setting']:<4g} "
              f"{row['qubits']:2d} qubits, {row['uses_per_run']:3d} uses per run, {row['expected_runs']:6d} runs, "
              f"{row['uses_in_all']:9,d} uses in all, error {row['largest_error']:.1e} {row['unit']}")
    print(f"Saved {len(rows)} runs in {out / 'qsvt.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    main(parser.parse_args().out)
