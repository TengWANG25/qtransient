"""Run the scaling study. Use --out DIR for new results and --check to compare."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import qtransient as qt

from emt_accuracy import CLOCKS, TARGET, series_rlc
from line_energization import build_circuit

ROOT = Path(__file__).resolve().parents[1]
TIMINGS = ("prepare_s", "gain_s", "solve_s", "wall_s")


def study():
    cases = [
        ("line", build_circuit(), "n4", "L1", 20e-6, 20e-3),
        ("line", build_circuit(), "n4", "L1", 10e-6, 20e-3),
        ("rlc", series_rlc(), "n2", "L", 10e-6, 5e-3),
    ]
    rows = []
    for case, c, node, branch, dt, end in cases:
        for method in ("unrefined", "fixed_2", "adaptive"):
            policy = (qt.VoltageTolerance(node, TARGET, max_refinements=6, on_failure="raise")
                      if method == "adaptive" else None)
            candidates = {}
            for m in CLOCKS:
                for scaled in (False, True):
                    solver = qt.HHLSolver(m, refine_iters=2 if method == "fixed_2" else 0)
                    candidates[f"m{m}" + ("-scaled" if scaled else "")] = (
                        qt.DiagonalScaling(solver) if scaled else solver)
            report = qt.benchmark(c, dt, end, node, candidates, current=branch, accuracy=policy)
            for row in report.rows[1:]:
                if policy and (not row["target_met"] or row["max_error_v"] > row["bound_v"] + 1e-10):
                    raise ArithmeticError("adaptive bound check failed")
                rows.append({**row, "case": case, "method": method})
    meta = {**report.metadata, "cases": ["line", "rlc"], "accuracy_scope": "adaptive rows only",
            "methods": ["unrefined", "fixed_2", "adaptive"], "reference_rows_included": False}
    meta["accuracy"].pop("node")  # monitored node is recorded per row
    return qt.BenchmarkReport(rows, meta)


def key(row):
    return (row["case"], float(row["dt_s"]), int(row["clock_qubits"]),
            row["method"], row.get("scaling", "none"))


def check(rows):
    actual = {key(r): r for r in rows}
    if len(rows) != 72 or len(actual) != len(rows):
        raise ValueError("expected 72 distinct configurations")
    for name, size in [("emt_accuracy.csv", 36), ("scaling.csv", 72)]:
        with (ROOT / "benchmarks" / name).open(encoding="utf-8") as stream:
            expected = list(csv.DictReader(stream))
        if len(expected) != size or len({key(r) for r in expected}) != size:
            raise ValueError(f"incomplete or duplicated data in {name}")
        for r in expected:
            got = actual[key(r)]
            for field in ("max_error_v", "max_error_a", "bound_v", "max_residual_a",
                          "expected_attempts", "logical_calls", "solver_kappa"):
                if got.get(field) is None or field not in r:
                    continue
                np.testing.assert_allclose(
                    got[field], float(r[field]), rtol=1e-6, atol=1e-10,
                    err_msg=f"{name}, {key(r)}, {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--check", action="store_true", help="Verify both shipped benchmark files.")
    args = parser.parse_args()
    report = study()
    if args.check:
        check(report.rows)
    args.out.mkdir(exist_ok=True, parents=True)
    report.to_json(args.out / "scaling.json")
    # Timings are machine-specific and remain in the JSON only.
    compact = [{k: v for k, v in row.items() if k not in TIMINGS} for row in report.rows]
    qt.BenchmarkReport(compact, report.metadata).to_csv(args.out / "scaling.csv")
    print(f"{len(compact)} candidates, {sum(r['target_met'] is True for r in compact)} "
          f"adaptive bounds met. Results in {args.out}")


if __name__ == "__main__":
    main()
